"""ComfyUI V3 nodes for Baidu Unlimited-SVG (image-to-SVG vectorization).

All nodes operate on ComfyUI's native CLIP, IMAGE, MASK, SVG, and STRING types,
integrating cleanly with ComfyUI's ModelPatcher VRAM management and stock Save SVG node.
"""

from __future__ import annotations

import io
import logging
import os
import random
import re
import time
from typing import Callable, Optional

import comfy.model_management
import comfy.ops
import folder_paths
import torch
from comfy_api.latest import IO, UI
from server import PromptServer

from .integration import UnlimitedSVGTE
from .model import (
    DEFAULT_PROMPT,
    PAD_GRAY,
    crop_svg_viewbox,
    drop_page_background,
    extract_svg,
    fill_masked,
    find_enclosing_close,
    find_restart,
    find_token_loop,
    keep_painted_shapes,
    mark_painted_part,
    mask_backing,
    mark_svg_part,
    overlay_refined_region,
    pull_edge_colors,
    repair_svg,
    stack_svg,
    svg_parts,
)

logger = logging.getLogger("UnlimitedSVG")

CAT = "image/svg"

REDO_MARKER = "<!--redo-->"
PREVIEW_EVENT = "unlimited_svg.preview"
PREVIEW_INTERVAL = 0.1  # minimum seconds between live preview updates
_TRAILING_CLOSERS_RE = re.compile(r"(?:\s*</[A-Za-z_][\w:.-]*\s*>)+\s*$")


def _continuation_parts(svg_text: str) -> tuple[str, Optional[str]]:
    """Split `continue_from` into (prefix to continue, suffix to keep after the redone element or None).

    With a `<!--redo-->` marker, the model fills the element enclosing the marker and the markup after the
    marker is kept. Without one, generation continues to the end; a complete document is reopened after its
    last element.
    """
    start = svg_text.find("<svg")
    if start == -1:
        raise ValueError("Unlimited-SVG: continue_from must contain <svg ...> markup.")
    text = svg_text[start:].replace("\r\n", "\n")  # the model emits \n; Windows line endings would tokenize differently
    if REDO_MARKER in text:
        prefix, suffix = text.split(REDO_MARKER, 1)
        if prefix.endswith(">"):
            prefix += "\n"  # the model ends a tag line with `>\n`; matching it keeps tokens on-distribution
        return prefix, suffix
    if text.rstrip().endswith("</svg>"):
        text = _TRAILING_CLOSERS_RE.sub("", text) + "\n"
    return text, None


def _make_svg_object(svg_strings: list[str]) -> IO.SVG.Type:
    return IO.SVG.Type([io.BytesIO(s.encode("utf-8")) for s in svg_strings])


def _require_unlimited_svg(model) -> None:
    if not isinstance(getattr(model, "cond_stage_model", None), UnlimitedSVGTE):
        raise TypeError("Unlimited-SVG nodes require an Unlimited-SVG model loaded via ComfyUI's stock Load CLIP node.")


def _generate_svg(
    model, image, mask, label: str, *, prompt: str, image_size: int, temperature: float, top_p: float, top_k: int,
    repetition_penalty: float, no_repeat_ngram_size: int, seed: int, max_tokens: int, stop_degenerate: bool,
    auto_close_svg: bool, prefix: str = "", suffix: Optional[str] = None,
    preview: Optional[Callable[[str], None]] = None,
) -> tuple[str, str]:
    """Generate one image's SVG; returns (svg_xml, raw_text). `prefix`/`suffix` come from `_continuation_parts`.
    `preview` receives the drawing so far as valid SVG whenever an element is completed (at most every
    PREVIEW_INTERVAL seconds) and at the end."""
    previewed = 0  # tokens covered by the last preview
    next_preview = 0.0

    def stop_check(ids: list[int]) -> bool:
        # polled every 16 tokens: cheap element-completion check for the preview, the rest every 64 tokens
        nonlocal previewed, next_preview
        if preview is not None and time.monotonic() >= next_preview:
            tail = model.decode(ids[previewed:])
            if "/>" in tail or "</" in tail:
                partial = repair_svg(prefix + model.decode(ids) + (suffix or ""))
                if partial is not None:
                    preview(partial)
                previewed, next_preview = len(ids), time.monotonic() + PREVIEW_INTERVAL
        if len(ids) % 64:
            return False
        generated = model.decode(ids)
        if suffix is not None and find_enclosing_close(generated) is not None:
            return True
        return stop_degenerate and (find_token_loop(ids) is not None or find_restart(prefix + generated) is not None)

    tokens = model.tokenize(prompt, image=image, mask=mask, image_size=image_size, svg_prefix=prefix)
    # Load model onto GPU via ComfyUI's native CLIP.load_model (respects VRAM management/offload).
    model.cond_stage_model.reset_clip_options()
    model.load_model(tokens)
    device = model.patcher.load_device
    model.cond_stage_model.set_clip_options({"layer": None, "execution_device": device})
    with comfy.model_management.cuda_device_context(device), comfy.ops.use_quantized_matmul(model.cond_stage_model, device):
        generated_ids = model.cond_stage_model.generate(
            tokens,
            do_sample=temperature > 0.0,
            max_length=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=0.0,
            repetition_penalty=repetition_penalty,
            seed=seed,
            no_repeat_ngram_size=no_repeat_ngram_size,
            stop_check=stop_check,
        )

    loop_start = find_token_loop(generated_ids) if stop_degenerate else None
    if loop_start is not None:
        logger.warning("Unlimited-SVG %s: decoding got stuck in a repetition loop after %d tokens; stopped and dropped the repeats.", label, loop_start)
        generated_ids = generated_ids[:loop_start]
    generated = model.decode(generated_ids, skip_special_tokens=True)
    if suffix is not None:
        close = find_enclosing_close(generated)
        if close is not None:
            generated = generated[:close]  # the kept suffix supplies the closing tag
    raw = prefix + generated
    restart = find_restart(raw) if stop_degenerate else None
    if restart is not None:
        logger.warning("Unlimited-SVG %s: the model started repainting the page; kept the drawing made before it.", label)
        raw = raw[:restart]
    raw = (raw + (suffix or "")).strip()
    svg_xml, complete = extract_svg(raw, auto_close=auto_close_svg)
    if not complete and loop_start is None and restart is None:
        logger.warning("Unlimited-SVG %s: output was truncated (max_tokens=%d) or mis-nested; auto-closed open XML tags.", label, max_tokens)
    if preview is not None:
        preview(svg_xml)
    return svg_xml, raw


def _preview_sender(node) -> Optional[Callable[[str], None]]:
    """Live preview for the executing node: the frontend extension (web/) draws the partial SVG on the node."""
    node_id = node.hidden.unique_id if node.hidden is not None else None
    if not node_id:
        return None
    return lambda svg: PromptServer.instance.send_sync(PREVIEW_EVENT, {"node": node_id, "svg": svg})


class UnlimitedSVGImageToSVG(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="UnlimitedSVG_ImageToSVG",
            display_name="Unlimited-SVG Image to SVG",
            category=CAT,
            search_aliases=["image to svg", "vectorize", "unlimited svg", "raster to vector", "trace svg"],
            description=(
                "Redraw any raster image (illustrations, diagrams, charts, icons, UI, CAD, or photos) "
                "into structured, editable SVG code using Baidu Unlimited-SVG. Outputs ComfyUI's native "
                "SVG type (compatible with Save SVG and Preview SVG) alongside the XML string."
            ),
            inputs=[
                IO.Clip.Input(
                    "model",
                    tooltip="Unlimited-SVG model loaded via ComfyUI's stock Load CLIP node.",
                ),
                IO.Image.Input(
                    "image",
                    tooltip="Input image (or batch of images) to convert to SVG.",
                ),
                IO.Float.Input(
                    "temperature",
                    default=0.0,
                    min=0.0,
                    max=2.0,
                    step=0.05,
                    tooltip=(
                        "0.0 = deterministic greedy decoding (recommended for diagrams, charts, CAD, UI, "
                        "icons, and text). Use 0.5-0.8 for natural photos to avoid repetitive strokes."
                    ),
                ),
                IO.Int.Input(
                    "max_tokens",
                    default=30000,
                    min=64,
                    max=32768,
                    step=1,
                    tooltip="Maximum SVG tokens to generate per image (auto-clamped to remaining 32,768 context; complex scenes can take 10,000-30,000 tokens).",
                ),
                IO.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    tooltip="Sampling seed (used when temperature > 0).",
                ),
                IO.Mask.Input(
                    "mask",
                    optional=True,
                    tooltip="Optional transparency mask (1.0 = transparent); composited onto white before padding.",
                ),
                IO.Float.Input(
                    "top_p",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    advanced=True,
                    tooltip="Nucleus sampling probability threshold (used when temperature > 0).",
                ),
                IO.Int.Input(
                    "top_k",
                    default=0,
                    min=0,
                    max=1000,
                    step=1,
                    advanced=True,
                    tooltip="Top-k sampling cutoff (0 = disabled, used when temperature > 0).",
                ),
                IO.Float.Input(
                    "repetition_penalty",
                    default=1.0,
                    min=0.5,
                    max=2.0,
                    step=0.01,
                    advanced=True,
                    tooltip="Token repetition penalty (1.0 = disabled, matching official Unlimited-SVG defaults).",
                ),
                IO.Int.Input(
                    "no_repeat_ngram_size",
                    default=0,
                    min=0,
                    max=64,
                    step=1,
                    advanced=True,
                    tooltip="Ban repeating n-grams of this length (0 = disabled).",
                ),
                IO.Combo.Input(
                    "image_size",
                    options=[2048, 1280, 1024],
                    default=2048,
                    advanced=True,
                    tooltip="Global canvas resolution (2048 is the native trained resolution of Unlimited-SVG).",
                ),
                IO.String.Input(
                    "prompt",
                    default=DEFAULT_PROMPT,
                    advanced=True,
                    tooltip="Prompt template sent to the model (default '<image> SVG:').",
                ),
                IO.Boolean.Input(
                    "auto_close_svg",
                    default=True,
                    advanced=True,
                    tooltip="If generation hits max_tokens before </svg>, close open XML tags so the SVG still renders.",
                ),
                IO.Boolean.Input(
                    "crop_to_aspect",
                    default=False,
                    advanced=True,
                    tooltip="Crop the root <svg> viewBox to the input image's original aspect ratio (removes square letterbox margins).",
                ),
                IO.Boolean.Input(
                    "stop_degenerate",
                    default=True,
                    advanced=True,
                    tooltip=(
                        "Stop early when the model gets stuck repeating itself or starts repainting the page from scratch, "
                        "and keep what was drawn before."
                    ),
                ),
                IO.String.Input(
                    "continue_from",
                    optional=True,
                    force_input=True,
                    tooltip=(
                        "SVG markup to continue instead of starting over (e.g. a previous svg_text). Cut it where generation "
                        "should resume; a complete SVG continues after its last element. To redo one part, empty a group and put "
                        "<!--redo--> inside it (e.g. <g id=\"eye\"><!--redo--></g>): only that group is regenerated and the rest "
                        "is kept. Use a new seed for each attempt."
                    ),
                ),
            ],
            outputs=[
                IO.SVG.Output(
                    display_name="svg",
                    tooltip="Native ComfyUI SVG object; plug directly into Save SVG or Preview SVG.",
                ),
                IO.String.Output(
                    display_name="svg_text",
                    tooltip="Clean extracted <svg>...</svg> XML markup (last image if batched).",
                ),
                IO.String.Output(
                    display_name="raw_text",
                    tooltip="Full raw decoded text output from the model.",
                ),
            ],
            hidden=[IO.Hidden.unique_id],
        )

    @classmethod
    def execute(
        cls,
        model,
        image,
        temperature: float = 0.0,
        max_tokens: int = 30000,
        seed: int = 0,
        mask=None,
        top_p: float = 1.0,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        image_size: int = 2048,
        prompt: str = DEFAULT_PROMPT,
        auto_close_svg: bool = True,
        crop_to_aspect: bool = False,
        stop_degenerate: bool = True,
        continue_from: str = None,
    ) -> IO.NodeOutput:
        _require_unlimited_svg(model)
        batch_size = int(image.shape[0])
        svgs: list[str] = []
        raw_texts: list[str] = []
        prefix, suffix = _continuation_parts(continue_from) if continue_from else ("", None)

        for i in range(batch_size):
            mask_i = None
            if mask is not None:
                mask_i = mask[min(i, mask.shape[0] - 1)] if mask.ndim == 3 else mask
            svg_xml, raw = _generate_svg(
                model, image[i], mask_i, f"image {i + 1}/{batch_size}",
                prompt=prompt, image_size=int(image_size), temperature=float(temperature), top_p=float(top_p),
                top_k=int(top_k), repetition_penalty=float(repetition_penalty),
                no_repeat_ngram_size=int(no_repeat_ngram_size), seed=int(seed) + i, max_tokens=int(max_tokens),
                stop_degenerate=stop_degenerate, auto_close_svg=auto_close_svg, prefix=prefix, suffix=suffix,
                preview=_preview_sender(cls),
            )
            if crop_to_aspect:
                svg_xml = crop_svg_viewbox(svg_xml, int(image.shape[2]), int(image.shape[1]))
            svgs.append(svg_xml)
            raw_texts.append(raw)

        return IO.NodeOutput(
            _make_svg_object(svgs),
            svgs[-1],
            "\n\n".join(raw_texts),
        )


def _image_mask(mask, height: int, width: int):
    """First mask of a MASK batch as [H, W] at the image's resolution."""
    m = (mask[0] if mask.ndim == 3 else mask).float()
    if tuple(m.shape) != (height, width):
        m = torch.nn.functional.interpolate(m[None, None], size=(height, width), mode="bilinear", align_corners=False)[0, 0]
    return m


def _refine_region(mask, width: int, height: int, context: float, feather: float):
    """Square crop (x0, y0, side) around the painted mask area plus the blend ellipse (cx, cy, rx, ry), in image pixels."""
    m = mask[0] if mask.ndim == 3 else mask
    ys, xs = torch.nonzero(m > 0.5, as_tuple=True)
    if xs.numel() == 0:
        raise ValueError("Unlimited-SVG Refine Region: the mask is empty. Paint the area to refine, e.g. in Load Image's mask editor.")
    sx, sy = width / m.shape[1], height / m.shape[0]
    x0, x1 = int(xs.min()) * sx, (int(xs.max()) + 1) * sx
    y0, y1 = int(ys.min()) * sy, (int(ys.max()) + 1) * sy
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    side = round(min(max(x1 - x0, y1 - y0) * context, width, height))
    left = round(min(max(cx - side * 0.5, 0), width - side))
    top = round(min(max(cy - side * 0.5, 0), height - side))
    # the ellipse's fully opaque core just reaches the farthest painted pixel (1.0 for a painted ellipse,
    # ~1.41 for a filled box); its feathered rim lies outside the paint but inside the crop
    hw, hh = (x1 - x0) * 0.5, (y1 - y0) * 0.5
    reach = float((((xs + 0.5) * sx - cx) / hw).square().add((((ys + 0.5) * sy - cy) / hh).square()).max().sqrt())
    outer = reach / (1.0 - feather)
    rx = min(hw * outer, cx - left, left + side - cx)
    ry = min(hh * outer, cy - top, top + side - cy)
    return (left, top, side), (cx, cy, rx, ry)


class UnlimitedSVGRefineRegion(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="UnlimitedSVG_RefineRegion",
            display_name="Unlimited-SVG Refine Region",
            category=CAT,
            search_aliases=["refine svg", "svg detail", "zoom svg", "fix svg region"],
            description=(
                "Redraw part of an SVG: either a painted area from a zoomed crop around it (more detail, drawn over the SVG), "
                "or an SVG part regenerated in place, picked from the list shown on the node or by painting over it."
            ),
            inputs=[
                IO.Clip.Input("model", tooltip="Unlimited-SVG model loaded via ComfyUI's stock Load CLIP node."),
                IO.Image.Input("image", tooltip="The image the SVG was generated from (same size)."),
                IO.SVG.Input("svg", tooltip="SVG to refine, e.g. from Unlimited-SVG Image to SVG."),
                IO.Mask.Input(
                    "region",
                    optional=True,
                    tooltip=(
                        "Area to redraw (required for zoom; for redo part it picks the part under the paint unless one is chosen "
                        "in the list). Paint it in Load Image's mask editor (right-click > Open in MaskEditor) and connect its MASK output."
                    ),
                ),
                IO.Combo.Input(
                    "method",
                    options=["zoom", "redo part"],
                    default="zoom",
                    tooltip=(
                        "zoom: vectorize a zoomed crop around the paint and draw it over the SVG (more detail for small "
                        "features like eyes). redo part: regenerate one SVG part (group) in place, picked from the list on "
                        "the node or by painting over it (fixes wrong or missing parts)."
                    ),
                ),
                IO.Int.Input(
                    "part",
                    default=0,
                    min=0,
                    max=9999,
                    tooltip=(
                        "redo part: the part to regenerate; click it in the list shown on this node after a run. 0 = the part "
                        "under the painted region, or, without a region, just list the parts."
                    ),
                ),
                IO.Float.Input(
                    "context",
                    default=3.0,
                    min=1.5,
                    max=8.0,
                    step=0.1,
                    tooltip="zoom: crop size as a multiple of the painted area. Lower zooms in for more detail but gives the model less context; about 3 works well.",
                ),
                IO.Combo.Input(
                    "edges",
                    options=["clean", "feathered"],
                    default="clean",
                    tooltip=(
                        "zoom: clean keeps the redrawn shapes that lie mostly under the paint, whole, so all edges are crisp shape "
                        "edges. feathered blends the whole redrawn crop in through a soft-edged ellipse."
                    ),
                ),
                IO.Float.Input(
                    "feather",
                    default=0.3,
                    min=0.05,
                    max=0.9,
                    step=0.05,
                    tooltip="zoom with feathered edges: width of the soft edge, as a fraction of the blend ellipse's radius.",
                ),
                IO.Float.Input("temperature", default=0.6, min=0.0, max=2.0, step=0.05, tooltip="Sampling temperature for the redraw (0.4-0.6 works best)."),
                IO.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, tooltip="Sampling seed; try a few for the best redraw."),
                IO.Int.Input("max_tokens", default=30000, min=64, max=32768, advanced=True, tooltip="Maximum tokens for the redraw."),
            ],
            outputs=[
                IO.SVG.Output(display_name="svg", tooltip="The SVG with the refined area drawn on top."),
                IO.String.Output(display_name="svg_text", tooltip="The refined SVG markup."),
            ],
            hidden=[IO.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, model, image, svg: IO.SVG.Type, region=None, method: str = "zoom", part: int = 0, context: float = 3.0,
                edges: str = "clean", feather: float = 0.3, temperature: float = 0.6, seed: int = 0, max_tokens: int = 30000) -> IO.NodeOutput:
        _require_unlimited_svg(model)
        height, width = int(image.shape[1]), int(image.shape[2])
        buf = svg.data[0]
        buf.seek(0)
        svg_xml = buf.read().decode("utf-8")
        sampling = dict(
            prompt=DEFAULT_PROMPT, image_size=2048, temperature=float(temperature), top_p=1.0, top_k=0,
            repetition_penalty=1.0, no_repeat_ngram_size=0, seed=int(seed), max_tokens=int(max_tokens),
            stop_degenerate=True, auto_close_svg=True,
        )
        parts = [{"index": i, "depth": depth, "label": label} for i, (_, depth, label) in enumerate(svg_parts(svg_xml), 1)]
        painted = _image_mask(region, height, width) > 0.5 if region is not None else None
        if method == "redo part" and part == 0 and painted is None:
            refined = svg_xml
            info = "Pick the part to redo in the list below, then queue again."
        elif method == "redo part":
            if part:
                marked, _ = mark_svg_part(svg_xml, int(part), REDO_MARKER)
                picked = f"#{part} {parts[part - 1]['label']}"
            else:
                marked, picked = mark_painted_part(svg_xml, painted.cpu().numpy(), (width, height), REDO_MARKER)
            prefix, suffix = _continuation_parts(marked)
            refined, _ = _generate_svg(model, image[0], None, "redo part", prefix=prefix, suffix=suffix, preview=_preview_sender(cls), **sampling)
            info = f"Redid {picked}"
        elif method == "zoom":
            if region is None:
                raise ValueError("Unlimited-SVG Refine Region: zoom needs a painted region; connect a MASK to region.")
            crop, ellipse = _refine_region(region, width, height, float(context), float(feather))
            x0, y0, side = crop
            region_svg, _ = _generate_svg(model, image[0, y0 : y0 + side, x0 : x0 + side], None, "refine region", preview=_preview_sender(cls), **sampling)
            if edges == "clean":
                region_svg = keep_painted_shapes(region_svg, painted[y0 : y0 + side, x0 : x0 + side].cpu().numpy(), (side, side))
                refined = overlay_refined_region(svg_xml, region_svg, (width, height), crop, ellipse, None)
            else:
                refined = overlay_refined_region(svg_xml, region_svg, (width, height), crop, ellipse, float(feather))
            info = f"Redrew a {side}x{side} px crop at ({x0}, {y0}) with {edges} edges"
        else:
            raise ValueError(f"Unlimited-SVG Refine Region: unknown method {method!r}")
        logger.info("Unlimited-SVG Refine Region: %s", info)
        # the frontend extension (web/) shows the parts as a clickable list on the node
        return IO.NodeOutput(_make_svg_object([refined]), refined, ui={"text": [info], "usvg_parts": parts})


class UnlimitedSVGLayeredImageToSVG(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="UnlimitedSVG_LayeredImageToSVG",
            display_name="Unlimited-SVG Layered Image to SVG",
            category=CAT,
            search_aliases=["layered svg", "svg layers", "subject background svg", "separate background svg"],
            description=(
                "Vectorize the background and the subject separately, then stack them: the subject is drawn on a plain "
                "grey canvas so the model reads it on its own, and the background is drawn with the subject filled in "
                "from its surroundings."
            ),
            inputs=[
                IO.Clip.Input("model", tooltip="Unlimited-SVG model loaded via ComfyUI's stock Load CLIP node."),
                IO.Image.Input("image", tooltip="Input image (or batch of images)."),
                IO.Mask.Input(
                    "subject",
                    tooltip="Mask of the subject (1 = subject), e.g. from a background-removal model or the mask editor. Soft masks work.",
                ),
                IO.Float.Input(
                    "temperature",
                    default=0.0,
                    min=0.0,
                    max=2.0,
                    step=0.05,
                    tooltip="0.0 = deterministic greedy decoding. Use 0.5-0.8 for illustrations and photos.",
                ),
                IO.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, tooltip="Sampling seed (used when temperature > 0)."),
                IO.Int.Input("max_tokens", default=30000, min=64, max=32768, advanced=True, tooltip="Maximum tokens per layer."),
                IO.Boolean.Input(
                    "fill_gaps",
                    default=True,
                    advanced=True,
                    tooltip=(
                        "Back the subject with the image's own colours inside the mask (smooth traced regions of a 16-colour "
                        "palette), so parts the model left uncovered or skipped don't show the background. Adds ~10 KB for flat "
                        "drawings, ~100-150 KB for detailed images."
                    ),
                ),
            ],
            outputs=[
                IO.SVG.Output(display_name="svg", tooltip="Subject stacked on the background (the subject is group id=\"subject\")."),
                IO.String.Output(display_name="svg_text", tooltip="The stacked SVG markup (last image if batched)."),
                IO.SVG.Output(display_name="background", tooltip="The background layer alone."),
                IO.SVG.Output(display_name="subject_svg", tooltip="The subject layer alone, on a transparent background."),
            ],
            hidden=[IO.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, model, image, subject, temperature: float = 0.0, seed: int = 0, max_tokens: int = 30000, fill_gaps: bool = True) -> IO.NodeOutput:
        _require_unlimited_svg(model)
        batch_size, height, width = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
        grey = torch.tensor(PAD_GRAY, dtype=image.dtype, device=image.device) / 255.0
        stacked, backgrounds, subjects = [], [], []
        for i in range(batch_size):
            m = _image_mask(subject[min(i, subject.shape[0] - 1)] if subject.ndim == 3 else subject, height, width).to(image.device)
            sampling = dict(
                prompt=DEFAULT_PROMPT, image_size=2048, temperature=float(temperature), top_p=1.0, top_k=0,
                repetition_penalty=1.0, no_repeat_ngram_size=0, seed=int(seed) + i, max_tokens=int(max_tokens),
                stop_degenerate=True, auto_close_svg=True,
            )
            label = f"image {i + 1}/{batch_size}"
            background_svg, _ = _generate_svg(model, fill_masked(image[i], m), None, f"{label} background", preview=_preview_sender(cls), **sampling)
            # a hard edge, recoloured from just inside: a soft matte blended into grey, or the cut-out's own rim of
            # anti-aliased background colour, would be traced by the model as a thin outline
            inside = m > 0.5
            alpha = inside[..., None].to(image.dtype)
            subject_rgb = pull_edge_colors(image[i], inside)
            subject_svg, _ = _generate_svg(model, subject_rgb * alpha + grey * (1 - alpha), None, f"{label} subject", preview=_preview_sender(cls), **sampling)
            subject_svg = drop_page_background(subject_svg, PAD_GRAY, (width, height))
            if fill_gaps:
                # without its grey page, anything the model left uncovered would show the background: back it with the image
                subject_svg = mask_backing(subject_svg, image[i].cpu(), m.cpu())
            stacked.append(stack_svg(background_svg, subject_svg, "subject"))
            backgrounds.append(background_svg)
            subjects.append(subject_svg)
        return IO.NodeOutput(_make_svg_object(stacked), stacked[-1], _make_svg_object(backgrounds), _make_svg_object(subjects))


class PreviewSVG(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="UnlimitedSVG_PreviewSVG",
            display_name="Preview SVG",
            category=CAT,
            search_aliases=["preview svg", "view svg", "vector preview"],
            description="Preview a native ComfyUI SVG directly in the node UI without saving to the output folder.",
            inputs=[IO.SVG.Input("svg")],
            outputs=[IO.SVG.Output(display_name="svg")],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, svg: IO.SVG.Type) -> IO.NodeOutput:
        temp_dir = folder_paths.get_temp_directory()
        prefix = f"unlimited_svg_preview_{random.randint(100000, 999999)}"
        full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(prefix, temp_dir)
        results: list[UI.SavedResult] = []
        for svg_bytes in svg.data:
            file = f"{filename}_{counter:05}_.svg"
            svg_bytes.seek(0)
            content = svg_bytes.read()
            with open(os.path.join(full_output_folder, file), "wb") as f:
                f.write(content)
            results.append(UI.SavedResult(filename=file, subfolder=subfolder, type=IO.FolderType.temp))
            counter += 1
        return IO.NodeOutput(svg, ui={"images": results})


class SVGToString(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="UnlimitedSVG_SVGToString",
            display_name="SVG to String",
            category=CAT,
            search_aliases=["svg to text", "svg string", "extract svg xml"],
            description="Decode a native ComfyUI SVG object into a UTF-8 SVG XML string.",
            inputs=[
                IO.SVG.Input("svg"),
                IO.Int.Input("index", default=0, min=0, max=4096, tooltip="Batch index to extract."),
            ],
            outputs=[IO.String.Output(display_name="svg_text")],
        )

    @classmethod
    def execute(cls, svg: IO.SVG.Type, index: int = 0) -> IO.NodeOutput:
        if not svg.data:
            return IO.NodeOutput("")
        buf = svg.data[min(max(0, int(index)), len(svg.data) - 1)]
        buf.seek(0)
        return IO.NodeOutput(buf.read().decode("utf-8"))


class StringToSVG(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="UnlimitedSVG_StringToSVG",
            display_name="String to SVG",
            category=CAT,
            search_aliases=["text to svg", "parse svg", "string to svg"],
            description=(
                "Extract and validate an <svg>...</svg> document from a text string (e.g. from Generate Text) "
                "and wrap it as a native ComfyUI SVG for Save SVG / Preview SVG."
            ),
            inputs=[
                IO.String.Input("svg_text", multiline=True, default=""),
                IO.Boolean.Input("auto_close_svg", default=True, advanced=True),
            ],
            outputs=[IO.SVG.Output(display_name="svg")],
        )

    @classmethod
    def execute(cls, svg_text: str, auto_close_svg: bool = True) -> IO.NodeOutput:
        svg_xml, _ = extract_svg(svg_text, auto_close=bool(auto_close_svg))
        return IO.NodeOutput(_make_svg_object([svg_xml]))


NODES = [
    UnlimitedSVGImageToSVG,
    UnlimitedSVGLayeredImageToSVG,
    UnlimitedSVGRefineRegion,
    PreviewSVG,
    SVGToString,
    StringToSVG,
]
