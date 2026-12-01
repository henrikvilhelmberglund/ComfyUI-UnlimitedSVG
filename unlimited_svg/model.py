"""Unlimited-SVG full multimodal model, image preprocessing, and SVG post-processing."""

from __future__ import annotations

import math
import re
from typing import Optional
from xml.etree import ElementTree

import comfy_kitchen
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps

import comfy.model_prefetch
import comfy.ops
from comfy.text_encoders.llama import RMSNorm, precompute_freqs_cis, rope_matrix

from .encoder import ImageEncoderViT, MlpProjector, VitModel
from .llm import DeepseekV2DecoderLayer, KVState, UnlimitedSVGLLMConfig, stack_experts

IMAGE_TOKEN = "<image>"
IMAGE_TOKEN_ID = 128815
BOS_TOKEN_ID = 0
EOS_TOKEN_ID = 1
DEFAULT_PROMPT = "<image> SVG:"
PAD_GRAY = (127, 127, 127)


def is_unlimited_svg_state_dict(sd: dict[str, torch.Tensor]) -> bool:
    """Detect a Baidu Unlimited-SVG checkpoint (raw HF or stacked/quantized converted)."""
    return (
        "model.sam_model.patch_embed.proj.weight" in sd
        and "model.projector.layers.weight" in sd
        and "model.view_seperator" in sd
        and "lm_head.weight" in sd
    )


def prepare_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Convert raw HF state_dict into our ComfyUI-native layout (idempotent on converted files)."""
    out = dict(sd)
    # Unused during inference: CLIP consumes SAM-ViT-B's feature map directly.
    out.pop("model.vision_model.embeddings.patch_embedding.weight", None)
    # Embedded tokenizer bytes are consumed by UnlimitedSVGTokenizer, not nn.Module weights.
    out.pop("unlimited_svg_tokenizer_json", None)
    return stack_experts(out)


def preprocess_comfy_image(
    image: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    image_size: int = 2048,
    alpha_bg: tuple[int, int, int] = (255, 255, 255),
) -> torch.Tensor:
    """Match baidu/Unlimited-SVG infer_hf.py preprocessing bit-for-bit.

    Args:
        image: Single ComfyUI image tensor (H, W, C) in [0, 1], C = 3 or 4.
        mask: Optional ComfyUI MASK tensor (H, W) in [0, 1] where 1.0 = transparent / masked out.
        image_size: Square canvas size (2048 = native Unlimited-SVG resolution).
        alpha_bg: RGB background color to composite transparent pixels onto (white by default).

    Returns:
        Normalized float32 tensor (1, 3, image_size, image_size) in [-1, 1].
    """
    img = image.detach().float().cpu().clamp(0.0, 1.0)
    rgb = img[..., :3]

    # Composite alpha channel (if RGBA) and/or ComfyUI MASK (where mask=1 means transparent) onto alpha_bg.
    bg = torch.tensor(alpha_bg, dtype=torch.float32).view(1, 1, 3) / 255.0
    if img.shape[-1] == 4:
        alpha = img[..., 3:4]
        rgb = rgb * alpha + bg * (1.0 - alpha)
    if mask is not None:
        m = mask.detach().float().cpu().clamp(0.0, 1.0)
        if m.ndim == 3:
            m = m[0]
        if m.shape[:2] != rgb.shape[:2]:
            m = torch.nn.functional.interpolate(
                m[None, None], size=rgb.shape[:2], mode="bilinear", align_corners=False
            )[0, 0]
        keep = (1.0 - m).unsqueeze(-1)
        rgb = rgb * keep + bg * (1.0 - keep)

    arr = (rgb.numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    pil = Image.fromarray(arr, mode="RGB")
    padded = ImageOps.pad(pil, (image_size, image_size), method=Image.Resampling.BICUBIC, color=PAD_GRAY)

    # BasicImageTransform(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)): ToTensor() then (x - 0.5) / 0.5
    tensor = torch.from_numpy(np.asarray(padded, dtype=np.float32)).permute(2, 0, 1) / 255.0
    tensor = (tensor - 0.5) / 0.5
    return tensor.unsqueeze(0)


def fill_masked(image: torch.Tensor, mask: torch.Tensor, work_size: int = 512) -> torch.Tensor:
    """Fill every pixel the mask touches (mask > 0.02, so a soft matte's edge, which still carries the subject's
    colour, is filled too) of an [H, W, C] image with the surrounding unmasked colours, growing inward one pixel
    per step: a simple inpaint that leaves flat backgrounds without the masked subject.
    The fill is computed at most `work_size` px on the long side (it only has to look plausible behind the
    subject) and only replaces masked pixels. A mask over the whole image leaves nothing to fill from: the image is
    returned as is."""
    hole = mask > 0.02
    if bool(hole.all()):
        return image
    height, width = hole.shape
    scale = min(1.0, work_size / max(height, width))
    size = (max(1, round(height * scale)), max(1, round(width * scale)))
    img = torch.nn.functional.interpolate(image.movedim(-1, 0)[None].float(), size=size, mode="area")
    known = 1.0 - torch.nn.functional.interpolate(hole[None, None].float(), size=size, mode="area").ceil()
    if not bool(known.any()):  # every reduced pixel touches the mask: work at full size
        img, known = image.movedim(-1, 0)[None].float(), (~hole).float()[None, None]
    img, _ = _grow_known(img * known, known)
    filled = torch.nn.functional.interpolate(img, size=(height, width), mode="bilinear", align_corners=False)[0].movedim(0, -1)
    return torch.where(hole[..., None], filled.to(image.dtype), image)


def _grow_known(img: torch.Tensor, known: torch.Tensor, steps: Optional[int] = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Grow the known pixels of a [1, C, H, W] image (unknown ones zeroed) outward one pixel per step, each new
    pixel taking the mean of its known neighbours; until all are known, or for `steps` steps."""
    channels = img.shape[1]
    spread = torch.ones((channels, 1, 3, 3), dtype=img.dtype, device=img.device)
    count_kernel = torch.ones((1, 1, 3, 3), dtype=img.dtype, device=img.device)
    step = 0
    while not bool(known.all()) and (steps is None or step < steps):
        count = torch.nn.functional.conv2d(known, count_kernel, padding=1)
        total = torch.nn.functional.conv2d(img, spread, padding=1, groups=channels)
        grow = (count > 0) & (known == 0)
        img = torch.where(grow, total / count.clamp(min=1.0), img)
        known = torch.where(grow, torch.ones_like(known), known)
        step += 1
    return img, known


def pull_edge_colors(image: torch.Tensor, inside: torch.Tensor) -> torch.Tensor:
    """Recolour the pixels of `inside` near its edge from the pixels just within: a cut-out keeps a rim of the
    anti-aliased background colour, which the model traces as a thin outline. Parts too thin to have an inner
    core keep their colours."""
    width = max(2, round(max(inside.shape) / 512))
    core = -torch.nn.functional.max_pool2d(-inside[None, None].float(), 2 * width + 1, 1, width)
    img, known = _grow_known(image.movedim(-1, 0)[None].float() * core, core, width)
    rim = inside & (core[0, 0] == 0) & (known[0, 0] > 0)
    return torch.where(rim[..., None], img[0].movedim(0, -1).to(image.dtype), image)


def num_image_tokens_for_size(image_size: int) -> int:
    """Number of visual tokens inserted for a square global view of side `image_size`."""
    grid = math.ceil((image_size // 16) / 4)
    return (grid + 1) * grid + 1


class UnlimitedSVGBackbone(nn.Module):
    """Matches checkpoint `model.*` prefix: DeepEncoder + DeepSeek-V2 MHA/MoE transformer."""

    def __init__(self, config: UnlimitedSVGLLMConfig, device=None, dtype=None, ops=comfy.ops.manual_cast):
        super().__init__()
        self.config = config
        expert_ops = ops if hasattr(ops, "MoEExperts") else comfy.ops.mixed_precision_ops({}, dtype)

        self.embed_tokens = ops.Embedding(config.vocab_size, config.hidden_size, device=device, dtype=dtype)
        self.layers = nn.ModuleList(
            [
                DeepseekV2DecoderLayer(config, i, device=device, dtype=dtype, ops=ops, expert_ops=expert_ops)
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, device=device, dtype=dtype)

        self.sam_model = ImageEncoderViT(device=device, dtype=dtype, ops=ops)
        self.vision_model = VitModel(device=device, dtype=dtype, ops=ops)
        self.projector = MlpProjector(input_dim=2048, n_embed=config.hidden_size, device=device, dtype=dtype, ops=ops)
        self.image_newline = nn.Parameter(torch.zeros(config.hidden_size, device=device, dtype=dtype))
        self.view_seperator = nn.Parameter(torch.zeros(config.hidden_size, device=device, dtype=dtype))

    @torch.inference_mode()
    def encode_image(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Encode (1, 3, H, W) tensor in [-1, 1] -> ((g + 1) * g + 1, 1280) visual embeddings."""
        sam_feat = self.sam_model(pixel_values)  # (1, 1024, g, g)
        clip_feat = self.vision_model(sam_feat)  # (1, 1 + g*g, 1024)
        fused = torch.cat((clip_feat[:, 1:], sam_feat.flatten(2).permute(0, 2, 1)), dim=-1)  # (1, g*g, 2048)
        proj = self.projector(fused)  # (1, g*g, 1280)

        _, hw, dim = proj.shape
        g = int(round(hw**0.5))
        grid = proj.view(g, g, dim)
        newline = comfy.ops.cast_to_input(self.image_newline, grid, copy=False)[None, None, :].expand(g, 1, dim)
        sep = comfy.ops.cast_to_input(self.view_seperator, grid, copy=False)[None, :]
        grid_nl = torch.cat((grid, newline), dim=1).reshape(-1, dim)
        return torch.cat((grid_nl, sep), dim=0)

    def init_state(self, capacity: int, device: torch.device, dtype: torch.dtype) -> dict:
        if capacity > self.config.max_position_embeddings:
            raise ValueError(f"Unlimited-SVG: sequence length {capacity} exceeds max_position_embeddings ({self.config.max_position_embeddings})")
        heads = self.config.num_key_value_heads
        head_dim = self.config.hidden_size // self.config.num_attention_heads
        positions = torch.arange(capacity, device=device, dtype=torch.float32).unsqueeze(0)
        rope = rope_matrix(precompute_freqs_cis(head_dim, positions, self.config.rope_theta, device=device))
        flash_decode = dtype == torch.bfloat16 and comfy_kitchen.flash_attention_decode_is_available(device)
        caches = []
        for _ in self.layers:
            k = torch.empty((1, capacity, heads, head_dim), device=device, dtype=dtype)
            caches.append((k, torch.empty_like(k)))
        return {
            "rope": rope,
            "kv": KVState(device, flash_decode),
            "caches": caches,
            # static decode inputs so per-layer CUDA graphs replay against fixed addresses
            "hidden": torch.empty((1, 1, self.config.hidden_size), device=device, dtype=dtype) if flash_decode else None,
            "decode_rope": torch.empty_like(rope[:, :, :1]) if flash_decode else None,
        }

    def forward_embeds(self, embeds: torch.Tensor, state: dict) -> torch.Tensor:
        t = embeds.shape[1]
        kv = state["kv"]
        n = kv.n
        decode = t == 1 and kv.lengths is not None
        if kv.lengths is not None:
            kv.position.fill_(n)
            kv.lengths.fill_(n + t)
        if decode:
            x = state["hidden"]
            x.copy_(embeds)
            freqs_cis = state["decode_rope"]
            freqs_cis.copy_(state["rope"][:, :, n : n + 1])
        else:
            x = embeds
            freqs_cis = state["rope"][:, :, n : n + t]

        queue = comfy.model_prefetch.make_prefetch_queue(list(self.layers), x.device, {"prefetch_dynamic_vbars": True})
        for layer, cache in zip(self.layers, state["caches"]):
            def core(layer=layer, cache=cache):
                nonlocal x
                out = layer(x, freqs_cis, cache, kv)
                if decode:
                    x.copy_(out)
                else:
                    x = out

            comfy.model_prefetch.prefetch_queue_pop(queue, x.device, layer, x.dtype, core=core, enable_graph=decode, malloc_scope="block")
        comfy.model_prefetch.prefetch_queue_pop(queue, x.device, None, malloc_scope="block")
        kv.n = n + t
        return self.norm(x)


class UnlimitedSVGForCausalLM(nn.Module):
    """Top-level Unlimited-SVG module matching checkpoint keys (`model.*` and `lm_head.*`)."""

    def __init__(self, config: Optional[UnlimitedSVGLLMConfig] = None, device=None, dtype=None, ops=comfy.ops.manual_cast):
        super().__init__()
        self.config = config or UnlimitedSVGLLMConfig()
        self.model = UnlimitedSVGBackbone(self.config, device=device, dtype=dtype, ops=ops)
        self.lm_head = ops.Linear(self.config.hidden_size, self.config.vocab_size, bias=False, device=device, dtype=dtype)


# ---------------------------------------------------------------------------
# SVG extraction & optional auto-repair
# ---------------------------------------------------------------------------

_SVG_COMPLETE_RE = re.compile(r"<svg\b.*?</svg>", re.DOTALL | re.IGNORECASE)
_SVG_START_RE = re.compile(r"<svg\b.*", re.DOTALL | re.IGNORECASE)
_TAG_TOKEN_RE = re.compile(r"<!\[CDATA\[.*?\]\]>|<\?.*?\?>|</?([A-Za-z_][\w:.-]*)(?:\s[^<>]*?)?/?>", re.DOTALL)
# Comments never render; this also catches comments the model closed with a bare `>` (`<!-- sleeve">`).
_COMMENT_RE = re.compile(r"<!--[^<>]*>")
_BARE_AMP_RE = re.compile(r"&(?!#?\w+;)")
_ATTR_RE = re.compile(r"""([^\s=/<>"']+)\s*=\s*("[^"]*"|'[^']*')""")


def _drop_duplicate_attributes(tag: str) -> str:
    """Keep the first of repeated attributes, as browsers do; XML rejects the whole document otherwise."""
    seen: set[str] = set()

    def keep_first(m: re.Match) -> str:
        if m.group(1) in seen:
            return ""
        seen.add(m.group(1))
        return m.group(0)

    return _ATTR_RE.sub(keep_first, tag)


def repair_svg(fragment: str) -> Optional[str]:
    """Best-effort fix of a truncated or slightly malformed `<svg ...>` stream so it parses as valid XML.

    Sampled output occasionally mis-nests or forgets closing tags, repeats an attribute, breaks a comment or an
    attribute quote, or leaves a bare `&`.
    """
    m = _SVG_START_RE.search(fragment)
    if m is None:
        return None
    text = _BARE_AMP_RE.sub("&amp;", _COMMENT_RE.sub("", m.group(0)))
    # Trim any partial/unclosed trailing tag (`<path d="M 10 ...`)
    last_lt = text.rfind("<")
    last_gt = text.rfind(">")
    if last_lt > last_gt:
        text = text[:last_lt]
    if not text.strip():
        return None

    stack: list[str] = []
    parts: list[str] = []
    last = 0
    for tok in _TAG_TOKEN_RE.finditer(text):
        raw = tok.group(0)
        name = tok.group(1)
        if name is None:
            continue
        # character data between tags: a `<` here starts a broken tag (e.g. an unclosed attribute quote), drop it
        parts.append(text[last : tok.start()].split("<", 1)[0])
        last = tok.end()
        if not raw.startswith("</"):
            parts.append(_drop_duplicate_attributes(raw))
            if not raw.endswith("/>"):
                stack.append(name)
            continue
        if name not in stack:  # stray closing tag
            continue
        while stack[-1] != name:
            parts.append(f"</{stack.pop()}>")
        parts.append(raw)
        stack.pop()
        if not stack:  # root closed: ignore anything after it
            break
    if stack:
        parts.append(text[last:])

    candidate = "".join(parts) + "".join(f"</{tag}>" for tag in reversed(stack))
    try:
        ElementTree.fromstring(candidate)
        return candidate
    except ElementTree.ParseError:
        return None


def find_token_loop(ids: list[int], max_period: int = 512, min_span: int = 256) -> Optional[int]:
    """Detect a degenerate decoding loop: the tail of `ids` repeating one period exactly for >= min_span tokens
    (and >= 4 periods). Returns the length to keep (up to and including the first period), or None."""
    n = len(ids)
    for p in range(1, max_period + 1):
        span = max(min_span, 4 * p)
        if span + p > n:
            break
        if ids[n - span :] == ids[n - span - p : n - p]:
            start = n - span
            while start > p and ids[start - 1] == ids[start - 1 - p]:
                start -= 1
            return start + p
    return None


_PATH_TAG_RE = re.compile(r"<path\b[^<>]*>")
_PAINT_ATTRS = ("d", "fill", "opacity", "fill-opacity")
_PAINT_ATTR_RES = [re.compile(rf'\s{name}="([^"]*)"') for name in _PAINT_ATTRS]


def _path_paint(tag: str) -> tuple[Optional[str], ...]:
    """Geometry and paint of a path tag: (d, fill, opacity, fill-opacity)."""
    return tuple(m.group(1) if (m := r.search(tag)) else None for r in _PAINT_ATTR_RES)


def find_restart(text: str, min_drawn: int = 20) -> Optional[int]:
    """Detect the model starting the drawing over: the first drawn path (the page background) painted again with
    the same geometry, fill and opacity after at least `min_drawn` other paths, hiding them. Returns the index of
    the repeated path, or None.

    Full-bleed images legitimately repeat a full-canvas rectangle as a base layer, right away as the panel
    background, or as a faint wash, so the paint must match and real drawing must lie in between."""
    defs_end = text.find("</defs>")
    tags = _PATH_TAG_RE.finditer(text, defs_end if defs_end != -1 else 0)
    first = next(tags, None)
    if first is None:
        return None
    background = _path_paint(first.group(0))
    if background[0] is None:
        return None
    for drawn, tag in enumerate(tags):
        if drawn >= min_drawn and _path_paint(tag.group(0)) == background:
            return tag.start()
    return None


def find_enclosing_close(text: str) -> Optional[int]:
    """Index of the closing tag in `text` that ends the element enclosing its start, or None if not reached yet."""
    depth = 0
    for tok in _TAG_TOKEN_RE.finditer(text):
        raw = tok.group(0)
        if tok.group(1) is None or raw.endswith("/>"):
            continue
        if not raw.startswith("</"):
            depth += 1
        elif depth == 0:
            return tok.start()
        else:
            depth -= 1
    return None


def extract_svg(raw_text: str, auto_close: bool = True) -> tuple[str, bool]:
    """Extract and validate `<svg>...</svg>` from raw model output.

    Returns:
        (svg_xml, is_complete): `is_complete` is True if a complete valid `</svg>` was present.
    """
    m = _SVG_COMPLETE_RE.search(raw_text)
    if m is not None:
        svg = m.group(0)
        try:
            ElementTree.fromstring(svg)
            return svg, True
        except ElementTree.ParseError:
            pass

    if auto_close:
        repaired = repair_svg(raw_text)
        if repaired is not None:
            return repaired, False

    raise RuntimeError(
        "Unlimited-SVG did not produce a valid <svg>...</svg> document. "
        "Try increasing max_tokens or adjusting temperature (e.g. 0.5-0.8 for photos)."
    )


_VIEWBOX_RE = re.compile(r'viewBox="([^"]+)"')
_WIDTH_RE = re.compile(r'\bwidth="[^"]+"')
_HEIGHT_RE = re.compile(r'\bheight="[^"]+"')


def crop_svg_viewbox(svg_xml: str, orig_width: int, orig_height: int) -> str:
    """Crop the root `<svg>` viewBox/width/height to the original image's aspect ratio.

    Unlimited-SVG pads non-square images onto a square canvas before vectorization and outputs
    a square `viewBox="0 0 V V"`. Updating the root `viewBox`, `width`, and `height` removes
    the empty letterbox margins cleanly without modifying any vector paths.
    """
    if orig_width <= 0 or orig_height <= 0 or orig_width == orig_height:
        return svg_xml
    open_end = svg_xml.find(">")
    if open_end == -1:
        return svg_xml
    tag = svg_xml[: open_end + 1]
    vb_match = _VIEWBOX_RE.search(tag)
    if vb_match is None:
        return svg_xml
    parts = vb_match.group(1).replace(",", " ").split()
    if len(parts) != 4:
        return svg_xml
    try:
        vx, vy, vw, vh = (float(p) for p in parts)
    except ValueError:
        return svg_xml
    if vw <= 0 or vh <= 0 or abs(vw - vh) > 1e-3:
        return svg_xml

    if orig_width > orig_height:
        new_w = vw
        new_h = vh * (orig_height / float(orig_width))
        new_x = vx
        new_y = vy + (vh - new_h) * 0.5
    else:
        new_h = vh
        new_w = vw * (orig_width / float(orig_height))
        new_y = vy
        new_x = vx + (vw - new_w) * 0.5

    fmt = lambda v: f"{v:.2f}".rstrip("0").rstrip(".")
    new_tag = _VIEWBOX_RE.sub(f'viewBox="{fmt(new_x)} {fmt(new_y)} {fmt(new_w)} {fmt(new_h)}"', tag, count=1)
    new_tag = _WIDTH_RE.sub(f'width="{fmt(new_w)}"', new_tag, count=1)
    new_tag = _HEIGHT_RE.sub(f'height="{fmt(new_h)}"', new_tag, count=1)
    return new_tag + svg_xml[open_end + 1 :]


def svg_frame(svg_xml: str) -> tuple[float, float, float]:
    """The square frame (x0, y0, size) the model drew the image in, undoing `crop_svg_viewbox`'s aspect crop."""
    tag = svg_xml[: svg_xml.find(">") + 1]
    vb_match = _VIEWBOX_RE.search(tag)
    if vb_match is None:
        raise ValueError("Unlimited-SVG: the SVG has no viewBox on its root <svg> element.")
    vx, vy, vw, vh = (float(p) for p in vb_match.group(1).replace(",", " ").split())
    size = max(vw, vh)
    return vx - (size - vw) * 0.5, vy - (size - vh) * 0.5, size


_REFINE_ID_RE = re.compile(r'id="refine(\d+)-region"')
_ID_REF_RE = re.compile(r'(\bid="|url\(#|href="#)([^")]+)')


def overlay_refined_region(
    svg_xml: str,
    region_svg: str,
    image_size: tuple[int, int],
    crop: tuple[float, float, float],
    ellipse: tuple[float, float, float, float],
    feather: Optional[float],
) -> str:
    """Draw `region_svg`, generated from the square crop (x0, y0, side) of the image, on top of `svg_xml`.
    With `feather`, it is blended in through a feathered elliptical mask (cx, cy, rx, ry); without, it is drawn
    as is (crisp edges; trim it first with `keep_painted_shapes`). Crop and ellipse are in image pixels.

    Both SVGs letterbox their image into a square frame (see `svg_frame`); the region is mapped through the
    image pixel coordinates that link the two frames.
    """
    width, height = image_size
    fx, fy, fsize = svg_frame(svg_xml)
    k = fsize / max(width, height)
    ox, oy = fx + (fsize - width * k) * 0.5, fy + (fsize - height * k) * 0.5
    rx0, ry0, rsize = svg_frame(region_svg)
    x0, y0, side = crop
    scale = k * side / rsize
    tx, ty = ox + k * x0 - rx0 * scale, oy + k * y0 - ry0 * scale

    prefix = f"refine{max((int(n) for n in _REFINE_ID_RE.findall(svg_xml)), default=-1) + 1}-"
    body = f'<g transform="translate({tx:.3f} {ty:.3f}) scale({scale:.6f})">{_namespaced_body(region_svg, prefix)}</g>\n'
    if feather is None:
        overlay = f'<g id="{prefix}region">\n{body}</g>\n'
    else:
        cx, cy, erx, ery = ellipse
        inner = max(0.0, 1.0 - feather)
        overlay = (
            f'<g id="{prefix}region" mask="url(#{prefix}mask)">\n'
            f'<defs><radialGradient id="{prefix}fade"><stop offset="{inner:.3f}" stop-color="#fff"/><stop offset="1" stop-color="#000"/></radialGradient>'
            f'<mask id="{prefix}mask"><ellipse cx="{ox + k * cx:.2f}" cy="{oy + k * cy:.2f}" rx="{k * erx:.2f}" ry="{k * ery:.2f}" fill="url(#{prefix}fade)"/></mask></defs>\n'
            f"{body}</g>\n"
        )
    end = svg_xml.rfind("</svg>")
    return svg_xml[:end] + overlay + svg_xml[end:]


def _namespaced_body(svg_xml: str, prefix: str) -> str:
    """Markup inside the root <svg>, with its ids (and references to them) prefixed so it can be merged."""
    ids = set(re.findall(r'\bid="([^"]+)"', svg_xml))
    body = svg_xml[svg_xml.find(">") + 1 : svg_xml.rfind("</svg>")]
    return _ID_REF_RE.sub(lambda m: m.group(1) + prefix + m.group(2) if m.group(2) in ids else m.group(0), body)


# ---------------------------------------------------------------------------
# Picking the SVG part under a painted mask (for redoing it in place)
# ---------------------------------------------------------------------------

_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_PATH_TOKEN_RE = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_PATH_ARITY = {"M": 2, "L": 2, "T": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "A": 7}
_TRANSFORM_RE = re.compile(r"(matrix|translate|scale|rotate|skewX|skewY)\s*\(([^)]*)\)")
_NON_RENDERED = {"defs", "clipPath", "mask", "linearGradient", "radialGradient", "pattern", "symbol", "marker", "filter", "style", "title", "desc", "metadata"}
_SHAPES = {"path", "ellipse", "circle", "rect", "polygon", "polyline", "line", "use", "text", "image"}

Matrix = tuple[float, float, float, float, float, float]
_IDENTITY: Matrix = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def _mat_mul(m: Matrix, n: Matrix) -> Matrix:
    a, b, c, d, e, f = m
    a2, b2, c2, d2, e2, f2 = n
    return (a * a2 + c * b2, b * a2 + d * b2, a * c2 + c * d2, b * c2 + d * d2, a * e2 + c * f2 + e, b * e2 + d * f2 + f)


def _translate(x: float, y: float) -> Matrix:
    return (1.0, 0.0, 0.0, 1.0, x, y)


def _parse_transform(value: Optional[str]) -> Matrix:
    m = _IDENTITY
    for name, args in _TRANSFORM_RE.findall(value or ""):
        v = [float(x) for x in _NUM_RE.findall(args)]
        if not v:
            continue
        if name == "matrix" and len(v) == 6:
            t = tuple(v)
        elif name == "translate":
            t = _translate(v[0], v[1] if len(v) > 1 else 0.0)
        elif name == "scale":
            t = (v[0], 0.0, 0.0, v[1] if len(v) > 1 else v[0], 0.0, 0.0)
        elif name == "rotate":
            r = math.radians(v[0])
            t = (math.cos(r), math.sin(r), -math.sin(r), math.cos(r), 0.0, 0.0)
            if len(v) == 3:
                t = _mat_mul(_mat_mul(_translate(v[1], v[2]), t), _translate(-v[1], -v[2]))
        elif name == "skewX":
            t = (1.0, 0.0, math.tan(math.radians(v[0])), 1.0, 0.0, 0.0)
        elif name == "skewY":
            t = (1.0, math.tan(math.radians(v[0])), 0.0, 1.0, 0.0, 0.0)
        else:
            continue
        m = _mat_mul(m, t)
    return m


def _path_points(d: str) -> list[tuple[float, float]]:
    """End and control points of a path; their hull bounds the drawn shape (arcs use their end points)."""
    pts: list[tuple[float, float]] = []
    x = y = sx = sy = 0.0
    cmd = None
    toks = _PATH_TOKEN_RE.findall(d)
    i = 0
    while i < len(toks):
        if toks[i].isalpha():
            cmd = toks[i]
            i += 1
            if cmd in "Zz":
                x, y = sx, sy
            continue
        if cmd is None or cmd in "Zz":
            break
        c, rel = cmd.upper(), cmd.islower()
        k = _PATH_ARITY[c]
        args = toks[i : i + k]
        if len(args) < k or any(t.isalpha() for t in args):  # malformed: skip to the next command
            i += next((n for n, t in enumerate(args) if t.isalpha()), len(args))
            cmd = None
            continue
        a = [float(v) for v in args]
        i += k
        if c == "H":
            x = a[0] + (x if rel else 0.0)
        elif c == "V":
            y = a[0] + (y if rel else 0.0)
        elif c == "A":
            x, y = a[5] + (x if rel else 0.0), a[6] + (y if rel else 0.0)
        else:
            ox, oy = (x, y) if rel else (0.0, 0.0)
            pts.extend((a[j] + ox, a[j + 1] + oy) for j in range(0, k, 2))
            x, y = pts[-1]
            if c == "M":
                sx, sy = x, y
                cmd = "l" if rel else "L"  # further pairs after a moveto are linetos
            continue
        pts.append((x, y))
    return pts


class _Element:
    __slots__ = ("name", "attrs", "start", "open_end", "close_start", "end", "children")

    def __init__(self, name: str, attrs: dict, start: int, open_end: int):
        self.name, self.attrs, self.start, self.open_end = name, attrs, start, open_end
        self.close_start = self.end = open_end
        self.children: list[_Element] = []


def _parse_elements(text: str) -> Optional[_Element]:
    """Element tree of (valid) SVG markup with source spans, so a part can be replaced without re-serializing."""
    root = None
    stack: list[_Element] = []
    for tok in _TAG_TOKEN_RE.finditer(text):
        raw, name = tok.group(0), tok.group(1)
        if name is None:
            continue
        if raw.startswith("</"):
            if stack and stack[-1].name == name:
                el = stack.pop()
                el.close_start, el.end = tok.start(), tok.end()
            continue
        el = _Element(name, {m.group(1): m.group(2)[1:-1] for m in _ATTR_RE.finditer(raw)}, tok.start(), tok.end())
        if stack:
            stack[-1].children.append(el)
        elif root is None:
            root = el
        if not raw.endswith("/>"):
            stack.append(el)
    return root


def _num(attrs: dict, key: str) -> float:
    m = _NUM_RE.match(attrs.get(key, ""))
    return float(m.group(0)) if m else 0.0


def _href(el: _Element) -> str:
    return el.attrs.get("href", el.attrs.get("xlink:href", "")).lstrip("#")


def _local_points(el: _Element, ids: dict) -> list[tuple[float, float]]:
    a = el.attrs
    if el.name == "path":
        return _path_points(a.get("d", ""))
    if el.name in ("polygon", "polyline"):
        v = [float(x) for x in _NUM_RE.findall(a.get("points", ""))]
        return list(zip(v[0::2], v[1::2]))
    if el.name in ("ellipse", "circle"):
        rx, ry = (_num(a, "r"), _num(a, "r")) if el.name == "circle" else (_num(a, "rx"), _num(a, "ry"))
        cx, cy = _num(a, "cx"), _num(a, "cy")
        return [(cx - rx, cy - ry), (cx + rx, cy + ry)]
    if el.name in ("rect", "image"):
        x, y = _num(a, "x"), _num(a, "y")
        return [(x, y), (x + _num(a, "width"), y + _num(a, "height"))]
    if el.name == "line":
        return [(_num(a, "x1"), _num(a, "y1")), (_num(a, "x2"), _num(a, "y2"))]
    if el.name == "text":
        return [(_num(a, "x"), _num(a, "y"))]
    if el.name == "use":
        ref = ids.get(_href(el))
        pts: list[tuple[float, float]] = []
        if ref is not None:
            _collect_points(ref, _translate(_num(a, "x"), _num(a, "y")), ids, pts, inside_ref=True)
        return pts
    return []


def _iter_shapes(el: _Element):
    if el.name in _SHAPES:
        yield el
    for child in el.children:
        yield from _iter_shapes(child)


def _collect_points(el: _Element, m: Matrix, ids: dict, out: list, inside_ref: bool = False) -> None:
    m = _mat_mul(m, _parse_transform(el.attrs.get("transform")))
    if el.name in _SHAPES:
        out.extend((m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]) for x, y in _local_points(el, ids))
    for child in el.children:
        if inside_ref or child.name not in _NON_RENDERED:
            _collect_points(child, m, ids, out, inside_ref)


def _rendered_leaves(svg_xml: str) -> tuple[_Element, dict, list[tuple[_Element, list[_Element], list[tuple[float, float]]]]]:
    """Parse the SVG; returns (root, ids, rendered shapes as (element, enclosing groups, points in SVG units))."""
    root = _parse_elements(svg_xml)
    if root is None:
        raise ValueError("Unlimited-SVG: could not parse the SVG.")
    ids: dict[str, _Element] = {}
    stack = [root]
    while stack:
        el = stack.pop()
        if "id" in el.attrs:
            ids[el.attrs["id"]] = el
        stack.extend(el.children)
    leaves: list = []

    def walk(el: _Element, m: Matrix, groups: list[_Element]) -> None:
        m = _mat_mul(m, _parse_transform(el.attrs.get("transform")))
        for child in el.children:
            if child.name in _NON_RENDERED:
                continue
            if child.name in ("g", "a"):
                walk(child, m, groups + [child])
            elif child.name in _SHAPES:
                pts: list[tuple[float, float]] = []
                _collect_points(child, m, ids, pts)
                if pts:
                    leaves.append((child, groups, pts))

    walk(root, _IDENTITY, [])
    return root, ids, leaves


def _paint_coverage(svg_xml: str, painted, image_size: tuple[int, int]):
    """Returns f(points) -> fraction of the points' bounding box covered by `painted` (bool [H, W] over the image)."""
    width, height = image_size
    fx, fy, fsize = svg_frame(svg_xml)
    k = fsize / max(width, height)
    ox, oy = fx + (fsize - width * k) * 0.5, fy + (fsize - height * k) * 0.5
    mh, mw = painted.shape
    sx, sy = mw / (width * k), mh / (height * k)  # svg units -> mask pixels

    def coverage(pts: list[tuple[float, float]]) -> float:
        x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
        y0, y1 = min(p[1] for p in pts), max(p[1] for p in pts)
        hits = 0
        for i in range(5):
            px = int((x0 + (x1 - x0) * (i + 0.5) / 5 - ox) * sx)
            for j in range(5):
                py = int((y0 + (y1 - y0) * (j + 0.5) / 5 - oy) * sy)
                hits += 0 <= px < mw and 0 <= py < mh and bool(painted[py, px])
        return hits / 25

    return coverage


def _remove_spans(text: str, elements: list[_Element]) -> str:
    for el in sorted(elements, key=lambda e: e.start, reverse=True):
        text = text[: el.start] + text[el.end :]
    return text


def keep_painted_shapes(svg_xml: str, painted, image_size: tuple[int, int]) -> str:
    """Drop every rendered shape not mostly under `painted`, so the SVG can be stacked with crisp shape edges."""
    _, _, leaves = _rendered_leaves(svg_xml)
    coverage = _paint_coverage(svg_xml, painted, image_size)
    return _remove_spans(svg_xml, [leaf for leaf, _, pts in leaves if coverage(pts) < 0.5])


def _hex_rgb(value: Optional[str]) -> Optional[tuple[int, int, int]]:
    v = (value or "").strip().lstrip("#")
    if not re.fullmatch(r"[0-9a-fA-F]{3}|[0-9a-fA-F]{6}", v):
        return None
    if len(v) == 3:
        v = "".join(c * 2 for c in v)
    return int(v[0:2], 16), int(v[2:4], 16), int(v[4:6], 16)


def drop_page_background(svg_xml: str, color: tuple[int, int, int], image_size: tuple[int, int], tolerance: int = 48) -> str:
    """Remove shapes covering the whole image painted in (about) `color`: the flat colour a layer was isolated on.
    Non-square images are letterboxed in the square frame, so the page then only spans the image's area."""
    width, height = image_size
    fx, fy, fsize = svg_frame(svg_xml)
    k = fsize / max(width, height)
    x0, y0 = fx + (fsize - width * k) * 0.5, fy + (fsize - height * k) * 0.5
    x1, y1 = x0 + width * k, y0 + height * k
    _, _, leaves = _rendered_leaves(svg_xml)
    drop = []
    for leaf, groups, pts in leaves:
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        covers = (min(max(xs), x1) - max(min(xs), x0)) * (min(max(ys), y1) - max(min(ys), y0)) >= 0.95 * (x1 - x0) * (y1 - y0)
        fill = next((el.attrs["fill"] for el in [leaf, *reversed(groups)] if "fill" in el.attrs), None)
        rgb = _hex_rgb(fill)
        if covers and rgb is not None and max(abs(a - b) for a, b in zip(rgb, color)) <= tolerance:
            drop.append(leaf)
    return _remove_spans(svg_xml, drop)


# marching squares: for corner bits tl=8, tr=4, br=2, bl=1, the cell's boundary segments between edge midpoints
_MS_SEGMENTS = {
    1: (("l", "b"),), 2: (("b", "r"),), 3: (("l", "r"),), 4: (("t", "r"),), 5: (("l", "b"), ("t", "r")),
    6: (("t", "b"),), 7: (("l", "t"),), 8: (("l", "t"),), 9: (("t", "b"),), 10: (("l", "t"), ("b", "r")),
    11: (("t", "r"),), 12: (("l", "r"),), 13: (("b", "r"),), 14: (("l", "b"),),
}
# edge midpoints in doubled cell units, relative to the square's top-left sample (cell centres are the samples)
_MS_MID = {"t": (2, 1), "r": (3, 2), "b": (2, 3), "l": (1, 2)}


def _trace_loops(region: np.ndarray) -> list[list[tuple[float, float]]]:
    """Closed outlines (outer and hole boundaries) of a boolean grid, in cell units, via marching squares."""
    g = np.pad(region, 1).astype(np.uint8)
    case = g[:-1, :-1] * 8 + g[:-1, 1:] * 4 + g[1:, 1:] * 2 + g[1:, :-1]
    neighbours: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for c, segments in _MS_SEGMENTS.items():
        ys, xs = np.nonzero(case == c)
        for y, x in zip(ys.tolist(), xs.tolist()):
            for a, b in segments:
                p = (2 * x + _MS_MID[a][0] - 3, 2 * y + _MS_MID[a][1] - 3)
                q = (2 * x + _MS_MID[b][0] - 3, 2 * y + _MS_MID[b][1] - 3)
                neighbours.setdefault(p, []).append(q)
                neighbours.setdefault(q, []).append(p)
    loops = []
    while neighbours:
        start, (nxt, *_) = next(iter(neighbours.items()))
        loop, prev, cur = [start], start, nxt
        neighbours[start].remove(nxt)
        neighbours[nxt].remove(start)
        while cur != start:
            loop.append(cur)
            step = neighbours[cur].pop()
            neighbours[step].remove(cur)
            if not neighbours[cur]:
                del neighbours[cur]
            prev, cur = cur, step
        del neighbours[start]
        loops.append([(x / 2.0, y / 2.0) for x, y in loop])
    return loops


def _simplify(points: list[tuple[float, float]], eps: float) -> list[tuple[float, float]]:
    """Douglas-Peucker on an open polyline (iterative)."""
    keep = [False] * len(points)
    keep[0] = keep[-1] = True
    stack = [(0, len(points) - 1)]
    while stack:
        i, j = stack.pop()
        (x0, y0), (x1, y1) = points[i], points[j]
        dx, dy = x1 - x0, y1 - y0
        norm = math.hypot(dx, dy) or 1.0
        best, best_d = -1, eps
        for k in range(i + 1, j):
            d = abs(dy * (points[k][0] - x0) - dx * (points[k][1] - y0)) / norm
            if d > best_d:
                best, best_d = k, d
        if best != -1:
            keep[best] = True
            stack += [(i, best), (best, j)]
    return [p for p, k in zip(points, keep) if k]


def _smooth_closed_path(loop: list[tuple[float, float]], eps: float, to_svg) -> str:
    """A closed loop as a smooth path: simplified, then quadratic curves through the midpoints of its edges."""
    far = max(range(len(loop)), key=lambda i: (loop[i][0] - loop[0][0]) ** 2 + (loop[i][1] - loop[0][1]) ** 2)
    pts = _simplify(loop[: far + 1], eps)[:-1] + _simplify(loop[far:] + [loop[0]], eps)[:-1]
    if len(pts) < 3:
        return ""
    fmt = lambda v: f"{v:.1f}".rstrip("0").rstrip(".")
    mid = lambda a, b: to_svg((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)
    x, y = mid(pts[-1], pts[0])
    d = [f"M{fmt(x)} {fmt(y)}"]
    for i, p in enumerate(pts):
        cx, cy = to_svg(*p)
        mx, my = mid(p, pts[(i + 1) % len(pts)])
        d.append(f"Q{fmt(cx)} {fmt(cy)} {fmt(mx)} {fmt(my)}")
    return "".join(d) + "Z"


def mask_backing(svg_xml: str, image: torch.Tensor, mask: torch.Tensor, cells: int = 384, colors: int = 16) -> str:
    """Put the image's own colours behind the drawing, inside the mask, as smooth traced regions of a `colors`-colour
    palette (group id="subject-backing"), sampled on a grid of at most `cells` per side.

    A subject vectorized on its own can leave parts of it uncovered (gaps between shapes, or a part the model
    misread and skipped); without its page, whatever is stacked below would show through there."""
    height, width = mask.shape
    scale = min(1.0, cells / max(height, width))
    size = (max(1, round(height * scale)), max(1, round(width * scale)))
    rgb = torch.nn.functional.interpolate(image.movedim(-1, 0)[None].float(), size=size, mode="area")[0].movedim(0, -1)
    # erode by one cell, so the backing stays inside the subject's own edge
    inside = -torch.nn.functional.max_pool2d(-(torch.nn.functional.interpolate(mask[None, None].float(), size=size, mode="area") > 0.5).float(), 3, 1, 1)[0, 0] > 0.5
    pixels = rgb[inside]
    if pixels.shape[0] == 0:
        return svg_xml
    # small k-means palette, seeded farthest-point so rare but distinct colours (e.g. a thin black line) get their own
    sample = pixels[torch.linspace(0, pixels.shape[0] - 1, min(4096, pixels.shape[0])).long()]
    centers = sample.mean(0, keepdim=True)
    while centers.shape[0] < min(colors, sample.shape[0]):
        centers = torch.cat((centers, sample[torch.cdist(sample, centers).amin(1).argmax()][None]))
    for _ in range(8):
        labels = torch.cdist(pixels, centers).argmin(1)
        for c in range(centers.shape[0]):
            members = pixels[labels == c]
            if members.shape[0]:
                centers[c] = members.mean(0)
    n = centers.shape[0]
    grid = torch.zeros(size, dtype=torch.long)
    grid[inside] = torch.cdist(pixels, centers).argmin(1)
    # majority filter: drop one-cell fringes of in-between colours at anti-aliased edges
    votes = torch.nn.functional.conv2d(
        (torch.nn.functional.one_hot(grid, n).movedim(-1, 0)[None].float() * inside.float()), torch.ones((n, 1, 3, 3)), padding=1, groups=n
    )[0]
    grid = torch.where(inside, votes.argmax(0), torch.full_like(grid, -1)).numpy()

    fx, fy, fsize = svg_frame(svg_xml)
    unit = fsize / max(width, height)  # svg units per image pixel
    ox, oy = fx + (fsize - width * unit) * 0.5, fy + (fsize - height * unit) * 0.5
    k = unit / scale  # svg units per grid cell
    to_svg = lambda x, y: (ox + x * k, oy + y * k)
    regions = []
    for c in range(n):
        region = grid == c
        if region.sum() < 4:
            continue
        # specks under ~3 cells are noise; neighbouring regions' strokes cover such spots
        loops = [loop for loop in _trace_loops(region) if abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(loop, loop[1:] + loop[:1]))) >= 6]
        d = "".join(_smooth_closed_path(loop, 0.7, to_svg) for loop in loops)
        if d:
            r, g, b = (int(round(float(v) * 255)) for v in centers[c].clamp(0, 1))
            regions.append((int(region.sum()), f"#{r:02x}{g:02x}{b:02x}", d))
    # larger regions first; a one-cell stroke in each region's colour covers seams between neighbouring regions
    paths = "".join(
        f'<path fill="{color}" fill-rule="evenodd" stroke="{color}" stroke-width="{k:.2f}" stroke-linejoin="round" d="{d}"/>'
        for _, color, d in sorted(regions, reverse=True)
    )
    open_end = svg_xml.find(">") + 1
    return svg_xml[:open_end] + f'\n<g id="subject-backing">{paths}</g>' + svg_xml[open_end:]


def stack_svg(base_xml: str, top_xml: str, layer_id: str) -> str:
    """Draw `top_xml` over `base_xml` as group `layer_id`; both were made from the same image, so their square
    frames map onto each other."""
    bx, by, bsize = svg_frame(base_xml)
    tx, ty, tsize = svg_frame(top_xml)
    scale = bsize / tsize
    body = _namespaced_body(top_xml, f"{layer_id}-")
    layer = f'<g id="{layer_id}" transform="translate({bx - tx * scale:.3f} {by - ty * scale:.3f}) scale({scale:.6f})">{body}</g>\n'
    end = base_xml.rfind("</svg>")
    return base_xml[:end] + layer + base_xml[end:]


def mark_painted_part(svg_xml: str, painted, image_size: tuple[int, int], marker: str) -> tuple[str, str]:
    """Replace the SVG part best matching the painted area with `marker`, for an in-place redo.

    `painted` is a boolean [H, W] array (the mask, any resolution) over the image the SVG was made from.
    Shapes mostly covered by the paint are selected; the group or placed `<use>` symbol whose shapes best
    coincide with that selection (Jaccard) is chosen. Returns (marked markup, description of the part).
    """
    root, ids, rendered = _rendered_leaves(svg_xml)
    under_paint = _paint_coverage(svg_xml, painted, image_size)
    leaves = [(leaf, groups, under_paint(pts) >= 0.5) for leaf, groups, pts in rendered]
    selected = {id(leaf) for leaf, _, under in leaves if under}
    if not selected:
        raise ValueError("Unlimited-SVG: no SVG shapes lie under the painted area; paint over the part to redo.")

    # a placed symbol counts as the shapes it draws, so a <use> of a 9-shape eye outweighs stray shapes nearby
    weight = {}
    for leaf, _, _ in leaves:
        ref = ids.get(_href(leaf)) if leaf.name == "use" else None
        weight[id(leaf)] = max(1, sum(1 for _ in _iter_shapes(ref))) if ref is not None else 1
    total = sum(weight.values())

    def size(shapes: set) -> int:
        return sum(weight[s] for s in shapes)

    candidates: dict[int, tuple[_Element, set]] = {}
    for leaf, groups, _ in leaves:
        for g in groups:
            candidates.setdefault(id(g), (g, set()))[1].add(id(leaf))
        if leaf.name == "use":
            candidates[id(leaf)] = (leaf, {id(leaf)})

    def score(shapes: set) -> float:
        return size(shapes & selected) / size(shapes | selected)

    def is_container(el: _Element) -> bool:  # e.g. a whole character: several named parts, too coarse to redo at once
        return sum(1 for c in el.children if c.name in ("g", "a") and "id" in c.attrs) >= 2

    best = max(
        (c for c in candidates.values() if c[1] & selected and size(c[1]) < 0.6 * total and not is_container(c[0])),
        key=lambda c: score(c[1]),
        default=None,
    )
    if best is None:
        # no group fits (e.g. everything drawn flat in one container): redo the best run of consecutive shapes.
        # Groups win otherwise: the model draws and closes them as whole parts, while the shapes under the paint
        # are often only small details of the part that needs redrawing (e.g. strands of missing bangs).
        best_run = None
        stack = [root]
        while stack:
            parent = stack.pop()
            stack.extend(c for c in parent.children if c.name in ("g", "a"))
            units = [(c, candidates[id(c)][1] if c.name in ("g", "a") else {id(c)})
                     for c in parent.children if id(c) in candidates or id(c) in weight]
            for i in range(len(units)):
                run: set = set()
                for j in range(i, len(units)):
                    run = run | units[j][1]
                    if size(run) >= 0.6 * total:
                        break
                    if run & selected and (best_run is None or score(run) > best_run[0]):
                        best_run = (score(run), units[i][0], units[j][0], run, parent)
        if best_run is None:
            raise ValueError("Unlimited-SVG: the painted area only matches the whole drawing; paint a smaller part.")
        _, first, last, shapes, parent = best_run
        where = f' in <g id="{parent.attrs["id"]}">' if "id" in parent.attrs else ""
        return (
            svg_xml[: first.start] + f'<g id="redo-part">{marker}</g>' + svg_xml[last.end :],
            f"{size(shapes)} consecutive shapes{where} ({size(shapes & selected)} under the paint)",
        )
    el, shapes = best
    if el.name == "use":
        return _mark_element(svg_xml, el, marker), f'<use href="#{_href(el)}"> (redrawn in place)'
    label = f'id="{el.attrs["id"]}"' if "id" in el.attrs else f"at offset {el.start}"
    return _mark_element(svg_xml, el, marker), f"<g {label}> ({size(shapes)} shapes, {size(shapes & selected)} under the paint)"


def _mark_element(svg_xml: str, el: _Element, marker: str) -> str:
    """Empty a group and put `marker` inside; a placed `<use>` symbol becomes a marked group drawn in place
    (a symbol in <defs> is drawn before its placement is known, so redoing it there lands it wrongly)."""
    if el.name == "use":
        return svg_xml[: el.start] + f'<g id="{_href(el)}">{marker}</g>' + svg_xml[el.end :]
    return svg_xml[: el.open_end] + marker + svg_xml[el.close_start :]


def svg_parts(svg_xml: str) -> list[tuple[_Element, int, str]]:
    """Redoable parts in drawing order: rendered groups and placed `<use>` symbols, as (element, depth, label)."""
    root, ids, leaves = _rendered_leaves(svg_xml)
    counts: dict[int, int] = {}
    for leaf, groups, _ in leaves:
        n = sum(1 for _ in _iter_shapes(ids[_href(leaf)])) if leaf.name == "use" and _href(leaf) in ids else 1
        for g in groups:
            counts[id(g)] = counts.get(id(g), 0) + n
        if leaf.name == "use":
            counts[id(leaf)] = n
    parts: list[tuple[_Element, int, str]] = []

    def walk(el: _Element, depth: int) -> None:
        for child in el.children:
            if child.name in _NON_RENDERED or id(child) not in counts:
                continue
            n = counts[id(child)]
            if child.name == "use":
                parts.append((child, depth, f"use #{_href(child)} ({n} shapes, redrawn in place)"))
            elif child.name in ("g", "a"):
                parts.append((child, depth, f"{child.attrs.get('id', '(unnamed group)')} ({n} shape{'s' if n != 1 else ''})"))
                walk(child, depth + 1)

    walk(root, 0)
    return parts


def mark_svg_part(svg_xml: str, index: int, marker: str) -> tuple[str, str]:
    """Mark part `index` (1-based, as numbered by `svg_parts`) for an in-place redo; returns (marked markup, listing)."""
    parts = svg_parts(svg_xml)
    listing = "\n".join(f"{'>' if i == index else ' '}{i:3d}  {'  ' * depth}{label}" for i, (_, depth, label) in enumerate(parts, 1))
    if not 1 <= index <= len(parts):
        raise ValueError(f"Unlimited-SVG: part {index} does not exist; this SVG has parts 1-{len(parts)}:\n{listing}")
    return _mark_element(svg_xml, parts[index - 1][0], marker), listing
