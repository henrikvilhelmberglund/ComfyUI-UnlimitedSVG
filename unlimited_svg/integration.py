"""Native ComfyUI CLIP / TextEncoder integration for Baidu Unlimited-SVG.

After `register()`:
  - Stock `Load CLIP` (`CLIPLoader`) automatically detects an Unlimited-SVG `.safetensors`
    checkpoint in `models/text_encoders` and returns a native ComfyUI `CLIP`.
  - That `CLIP` works seamlessly with both `Unlimited-SVG Image to SVG` and ComfyUI's
    stock `Generate Text` (`TextGenerateV2`) node.
"""

from __future__ import annotations

import gzip
import logging
from typing import Any, Callable, Optional

import torch

import comfy.model_management
import comfy.model_prefetch
import comfy.ops
import comfy.sd
import comfy.utils
from comfy.text_encoders.llama import apply_penalty, penalty_active

from .model import (
    BOS_TOKEN_ID,
    DEFAULT_PROMPT,
    EOS_TOKEN_ID,
    IMAGE_TOKEN,
    UnlimitedSVGForCausalLM,
    is_unlimited_svg_state_dict,
    prepare_state_dict,
    preprocess_comfy_image,
)

logger = logging.getLogger("UnlimitedSVG")

TOKENIZER_KEY = "unlimited_svg_tokenizer_json"


def _decode_embedded_tokenizer(raw: Any):
    """Build a `tokenizers.Tokenizer` from embedded uint8 tensor (gzip or UTF-8), bytes, or JSON str."""
    from tokenizers import Tokenizer

    if raw is None:
        raise ValueError(
            "Unlimited-SVG checkpoint does not contain an embedded tokenizer (`unlimited_svg_tokenizer_json`). "
            "Download the ComfyUI checkpoint from https://huggingface.co/nynxz/Unlimited-SVG or convert the "
            "upstream weights with `scripts/convert.py --input ... --tokenizer tokenizer.json --output ...`."
        )
    if torch.is_tensor(raw):
        data = raw.detach().cpu().contiguous().numpy().tobytes()
    elif isinstance(raw, (bytes, bytearray, memoryview)):
        data = bytes(raw)
    elif isinstance(raw, str):
        return Tokenizer.from_str(raw)
    else:
        raise TypeError(f"Unsupported embedded tokenizer payload type: {type(raw).__name__}")

    if data[:2] == b"\x1f\x8b":
        json_str = gzip.decompress(data).decode("utf-8")
    else:
        json_str = data.decode("utf-8")
    return Tokenizer.from_str(json_str)


class UnlimitedSVGTokenizer:
    """ComfyUI CLIP-compatible tokenizer loaded directly from the checkpoint's embedded tokenizer."""

    def __init__(self, embedding_directory=None, tokenizer_data=None):
        raw = (tokenizer_data or {}).get(TOKENIZER_KEY)
        self._raw_tokenizer = raw
        self.tok = _decode_embedded_tokenizer(raw)

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        return self.tok.decode(list(token_ids), skip_special_tokens=skip_special_tokens)

    def tokenize_with_weights(
        self,
        text: str,
        return_word_ids: bool = False,
        image: Optional[torch.Tensor] = None,
        images: Optional[list[torch.Tensor]] = None,
        mask: Optional[torch.Tensor] = None,
        image_size: int = 2048,
        alpha_bg: tuple[int, int, int] = (255, 255, 255),
        skip_template: bool = False,
        svg_prefix: str = "",
        **kwargs,
    ) -> dict[str, list[list[tuple[Any, float]]]]:
        """Build token stream matching `modeling_unlimitedsvg.py` plain SFT prompt formatting.

        Image placeholders are carried as `{"type": "image", "data": tensor, "image_size": int}`
        dicts and expanded into DeepEncoder embeddings inside `UnlimitedSVGTE.embeds`.
        `svg_prefix` is already-generated SVG markup appended after the prompt, so generation continues it.
        """
        img_list: list[torch.Tensor] = []
        if image is not None:
            if image.ndim == 4:
                for i in range(image.shape[0]):
                    img_list.append(image[i])
            else:
                img_list.append(image)
        if images:
            for im in images:
                if im is None:
                    continue
                if im.ndim == 4:
                    for i in range(im.shape[0]):
                        img_list.append(im[i])
                else:
                    img_list.append(im)

        prompt = (text or "").strip()
        if not prompt and img_list and not skip_template:
            prompt = DEFAULT_PROMPT
        elif img_list and IMAGE_TOKEN not in prompt and not skip_template:
            prompt = f"{IMAGE_TOKEN} {prompt}"

        splits = prompt.split(IMAGE_TOKEN)
        items: list[Any] = [BOS_TOKEN_ID]

        for idx, img in enumerate(img_list):
            if idx < len(splits):
                seg = splits[idx]
                if seg:
                    items.extend(self.encode(seg))
            img_mask = None
            if mask is not None:
                if mask.ndim == 3:
                    img_mask = mask[min(idx, mask.shape[0] - 1)]
                else:
                    img_mask = mask
            pixel_values = preprocess_comfy_image(img, mask=img_mask, image_size=image_size, alpha_bg=alpha_bg)
            items.append({"type": "image", "data": pixel_values, "image_size": image_size})

        tail = IMAGE_TOKEN.join(splits[len(img_list) :]) if len(splits) > len(img_list) else ""
        if tail:
            items.extend(self.encode(tail))
        if svg_prefix:
            items.extend(self.encode(svg_prefix))

        return {"unlimited_svg": [[(item, 1.0) for item in items]]}

    def state_dict(self) -> dict:
        if torch.is_tensor(self._raw_tokenizer):
            return {TOKENIZER_KEY: self._raw_tokenizer}
        return {}


def _sample_next_token(
    logits: torch.Tensor,
    do_sample: bool,
    temperature: float,
    top_k: int,
    top_p: float,
    min_p: float,
    gen: torch.Generator,
) -> torch.Tensor:
    """Pick the next token on the logits' device; returns a 1-element long tensor without a host sync."""
    if not do_sample or temperature <= 0.0:
        return logits.argmax().view(1)
    logits = logits / float(temperature)
    if top_k and top_k > 0:
        k = min(int(top_k), logits.shape[-1])
        kth = torch.topk(logits, k)[0][-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    if min_p and min_p > 0.0:
        probs = probs.masked_fill(probs < float(min_p) * probs.max(), 0.0)
    if top_p and top_p < 1.0:
        sorted_p, idx = probs.sort(descending=True)
        drop = sorted_p.cumsum(-1) - sorted_p > float(top_p)
        probs = probs.scatter(0, idx, sorted_p.masked_fill(drop, 0.0))
    return torch.multinomial(probs, 1, generator=gen)


class UnlimitedSVGTE(torch.nn.Module):
    """ComfyUI CLIP `cond_stage_model` wrapping `UnlimitedSVGForCausalLM`."""

    def __init__(self, device="cpu", dtype=None, model_options=None, **kwargs):
        super().__init__()
        model_options = model_options or {}
        quant = model_options.get("quantization_metadata", None)
        # Native trained dtype is bfloat16; avoid silently downcasting bf16 weights to fp16
        # when loaded through stock Load CLIP (whose default text_encoder_dtype may be fp16).
        if quant is None and (dtype is None or dtype == torch.float16):
            dtype = torch.bfloat16
        ops = model_options.get("custom_operations", None) or (
            comfy.ops.mixed_precision_ops(quant, dtype, full_precision_mm=True) if quant else comfy.ops.manual_cast
        )
        self.net = UnlimitedSVGForCausalLM(device=device, dtype=dtype, ops=ops)
        self.dtypes = {dtype}
        self.compute_dtype = torch.float32 if dtype == torch.float32 else torch.bfloat16
        self.execution_device = None

    def set_clip_options(self, options: dict) -> None:
        self.execution_device = options.get("execution_device", self.execution_device)

    def reset_clip_options(self) -> None:
        self.execution_device = None

    def load_sd(self, sd: dict[str, torch.Tensor]):
        prepared = prepare_state_dict(sd)
        assign = getattr(self, "can_assign_sd", False)
        missing, unexpected = self.net.load_state_dict(prepared, strict=False, assign=assign)
        if missing:
            logger.warning("Unlimited-SVG missing %d keys (first 5: %s)", len(missing), missing[:5])
        if unexpected:
            logger.debug("Unlimited-SVG ignored %d unexpected keys (first 5: %s)", len(unexpected), unexpected[:5])
        return missing, unexpected

    def memory_estimation_function(self, tokens, device=None) -> int:
        # fp32 SAM-ViT-B + CLIP-L-14 activations (~2 GB), freed before the fixed-capacity KV cache (~2 GB at 32k) is allocated.
        n_images = 0
        if tokens:
            for t in next(iter(tokens.values()))[0]:
                if isinstance(t[0], dict) and t[0].get("type") == "image":
                    n_images += 1
        return max(1, n_images) * 2_000_000_000 + 1_500_000_000

    def _build_embeds(self, items: list[Any], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        run: list[int] = []
        for item in items + [None]:
            if isinstance(item, int):
                run.append(item)
                continue
            if run:
                tok_ids = torch.tensor([run], dtype=torch.long, device=device)
                parts.append(self.net.model.embed_tokens(tok_ids, out_dtype=dtype)[0])
                run = []
            if isinstance(item, dict) and item.get("type") == "image":
                # fp32 compute for the vision encoder: bf16 drifts ~14% from fp32 on its 2048px tokens and
                # measurably costs SVG fidelity, for ~0.35 s and ~1 GB of transient activations
                pix = item["data"].to(device=device, dtype=torch.float32)
                parts.append(self.net.model.encode_image(pix).to(dtype))
        return torch.cat(parts, dim=0).unsqueeze(0)

    @torch.inference_mode()
    def generate(
        self,
        tokens,
        do_sample: bool = False,
        max_length: int = 30000,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        seed: Optional[int] = None,
        presence_penalty: float = 0.0,
        mtp: Any = True,
        no_repeat_ngram_size: int = 0,
        stop_check: Optional[Callable[[list[int]], bool]] = None,
    ) -> list[int]:
        """`stop_check(generated_ids)` is polled every 16 tokens; returning True ends generation early."""
        device = self.execution_device or comfy.model_management.get_torch_device()
        dtype = self.compute_dtype
        if comfy.model_management.is_device_cpu(device) and dtype == torch.bfloat16:
            dtype = torch.float32

        items = [t[0] for t in next(iter(tokens.values()))[0]]
        x = self._build_embeds(items, device, dtype)

        max_pos = self.net.config.max_position_embeddings
        prompt_len = int(x.shape[1])
        budget = min(int(max_length), max(1, max_pos - prompt_len))
        state = self.net.model.init_state(prompt_len + budget, device=device, dtype=dtype)

        gen = torch.Generator(device=device).manual_seed(int(seed) if seed is not None else 0)
        out: list[int] = []
        penalty_mask = torch.zeros((self.net.config.vocab_size,), dtype=torch.bool, device=device) if penalty_active(repetition_penalty, presence_penalty) else None
        ngram_n = int(no_repeat_ngram_size or 0)
        ngram_table: dict[tuple[int, ...], set[int]] = {}

        compile_allocations = comfy.model_prefetch.malloc_graph_enabled(device)
        embed = self.net.model.embed_tokens
        pbar = comfy.utils.ProgressBar(budget)
        token_buf = torch.empty((1, 1), dtype=torch.long, device=device)

        try:
            for step in range(budget):
                if step > 0:
                    if compile_allocations:
                        comfy.model_prefetch.malloc_graph_begin(device)
                    x = embed(token_buf, out_dtype=dtype)
                h = self.net.model.forward_embeds(x, state)[:, -1]
                logits = self.net.lm_head(h).float()[0]

                if penalty_mask is not None:
                    logits = torch.where(penalty_mask, apply_penalty(logits, repetition_penalty, presence_penalty), logits)
                if ngram_n > 0 and len(out) >= ngram_n - 1:
                    banned = ngram_table.get(tuple(out[len(out) - ngram_n + 1 :]))
                    if banned:
                        logits[torch.tensor(sorted(banned), dtype=torch.long, device=device)] = float("-inf")

                token_buf.view(-1).copy_(_sample_next_token(logits, do_sample, temperature, top_k, top_p, min_p, gen))
                if penalty_mask is not None:
                    penalty_mask.index_fill_(0, token_buf.view(-1), True)
                del h, logits, x
                if step > 0 and compile_allocations:
                    comfy.model_prefetch.malloc_graph_end()

                tok = int(token_buf)
                if step == 0 and hasattr(embed, "_v"):
                    # prefill's transients can evict body pages and lower the VBAR watermark: let the decode fault them back
                    vbar = embed._v[0]
                    comfy.model_management.reset_cast_buffers()
                    vbar.set_watermark(vbar.max_size)
                if tok == EOS_TOKEN_ID:
                    break

                if ngram_n > 0 and len(out) >= ngram_n - 1:
                    ngram_table.setdefault(tuple(out[len(out) - ngram_n + 1 :]), set()).add(tok)
                out.append(tok)
                if (step & 15) == 0:
                    pbar.update_absolute(step + 1, budget)
                    comfy.model_management.throw_exception_if_processing_interrupted()
                if stop_check is not None and (len(out) & 15) == 0 and stop_check(out):
                    break
        finally:
            comfy.model_prefetch.cleanup_prefetch_queues()

        pbar.update_absolute(budget, budget)
        return out

    def get_dynamic_vram__units(self):
        # one VBAR unit per decoder layer, so the decode loop can capture and replay per-layer CUDA graphs
        return list(self.net.model.layers), []


def clip_target():
    class Target:
        params = {}
        clip = UnlimitedSVGTE
        tokenizer = UnlimitedSVGTokenizer

    return Target()


def _extract_tokenizer_data(sd: dict[str, torch.Tensor], extra: Optional[dict] = None) -> dict[str, Any]:
    tok_data = dict(extra) if extra else {}
    if TOKENIZER_KEY in sd:
        tok_data[TOKENIZER_KEY] = sd[TOKENIZER_KEY]
    return tok_data


def register() -> None:
    """Hook ComfyUI's stock Load CLIP loader (non-destructive, idempotent)."""
    load_te = comfy.sd.load_text_encoder_state_dicts
    if not getattr(load_te, "_unlimited_svg", False):
        def load_text_encoder_state_dicts(state_dicts=[], **kwargs):
            if len(state_dicts) != 1 or not is_unlimited_svg_state_dict(state_dicts[0]):
                return load_te(state_dicts, **kwargs)
            embedding_directory = kwargs.get("embedding_directory")
            tokenizer_data = _extract_tokenizer_data(state_dicts[0], kwargs.get("tokenizer_data"))
            model_options = dict(kwargs.get("model_options", {}))
            disable_dynamic = kwargs.get("disable_dynamic", False)
            quant = comfy.utils.detect_layer_quantization(state_dicts[0], "")
            model_options = {
                "initial_device": comfy.model_management.text_encoder_offload_device(),
                **model_options,
            }
            if quant is not None:
                model_options["quantization_metadata"] = quant
            return comfy.sd.CLIP(
                clip_target(),
                embedding_directory=embedding_directory,
                tokenizer_data=tokenizer_data,
                parameters=comfy.utils.calculate_parameters(state_dicts[0]),
                state_dict=state_dicts,
                model_options=model_options,
                disable_dynamic=disable_dynamic,
            )

        load_text_encoder_state_dicts._unlimited_svg = True
        comfy.sd.load_text_encoder_state_dicts = load_text_encoder_state_dicts
        logger.info("Unlimited-SVG: registered native support with Load CLIP")
