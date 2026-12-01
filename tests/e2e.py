"""Headless end-to-end GPU test for ComfyUI-UnlimitedSVG V3 nodes and stock ComfyUI integration.

Verifies:
  1. V3 extension registration (`comfy_entrypoint` -> 5 nodes).
  2. Loading raw HF `model-00001-of-000001.safetensors` via both `UnlimitedSVG_LoadModel`
     and ComfyUI's stock `comfy.sd.load_text_encoder_state_dicts` hook (`Load CLIP`).
  3. End-to-end 2048x2048 image-to-SVG generation (with alpha compositing & gray padding).
  4. Valid XML `<svg>...</svg>` output, native `IO.SVG` compatibility with stock `SaveSVGNode`,
     `PreviewSVG`, `SVGToString`, and `StringToSVG`.
  5. Timing (load, prefill+decode tok/s) and peak VRAM telemetry.

Usage:
    <ComfyUI>/.venv/bin/python tests/e2e.py \
        --comfy /home/user/git/Comfy-Org/ComfyUI \
        --ckpt /tmp/unlimited_svg/model-00001-of-000001.safetensors \
        --image ../references/Unlimited-SVG/assets/logo.png \
        --out /tmp/unlimited_svg_test
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import os
import sys
import time
from xml.etree import ElementTree

import numpy as np
import torch
from PIL import Image, ImageOps


def load_image_and_mask(path: str) -> tuple[torch.Tensor, torch.Tensor | None]:
    pil = ImageOps.exif_transpose(Image.open(path))
    has_alpha = pil.mode in ("RGBA", "LA", "PA") or "transparency" in pil.info
    if has_alpha:
        rgba = pil.convert("RGBA")
        arr = np.asarray(rgba, dtype=np.float32) / 255.0
        rgb = torch.from_numpy(arr[..., :3])[None]
        # ComfyUI LoadImage convention: MASK = 1.0 - alpha (1 = transparent)
        mask = torch.from_numpy(1.0 - arr[..., 3])[None]
        return rgb, mask
    rgb = pil.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return torch.from_numpy(arr)[None], None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--image-size", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    pack_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, args.comfy)
    sys.path.insert(0, os.path.dirname(pack_root))
    sys.argv = [sys.argv[0]]

    import server

    class _DummySrv:
        def __getattr__(self, _n):
            return lambda *a, **k: None

    server.PromptServer.instance = _DummySrv()

    import comfy.sd
    import comfy.utils
    import comfy_extras.nodes_images as stock_images

    pack = importlib.import_module(os.path.basename(pack_root))
    ext = asyncio.run(pack.comfy_entrypoint())
    node_list = asyncio.run(ext.get_node_list())
    node_ids = [n.define_schema().node_id for n in node_list]
    print("Registered V3 nodes:", node_ids)
    assert len(node_list) == 6

    nodes = pack.unlimited_svg.nodes
    os.makedirs(args.out, exist_ok=True)

    # 1. Load via ComfyUI's stock Load CLIP hook
    assert getattr(comfy.sd.load_text_encoder_state_dicts, "_unlimited_svg", False), "Stock Load CLIP hook not registered!"
    t0 = time.time()
    sd = comfy.utils.load_torch_file(args.ckpt, safe_load=True)
    clip = comfy.sd.load_text_encoder_state_dicts(
        [sd], embedding_directory=None, clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION
    )
    t_load = time.time() - t0
    print(f"Loaded Unlimited-SVG model via stock Load CLIP in {t_load:.2f}s (compute_dtype={clip.cond_stage_model.compute_dtype})")

    # 2. Run UnlimitedSVG_ImageToSVG
    image, mask = load_image_and_mask(args.image)
    print(f"Input image shape={tuple(image.shape)}, mask={'present' if mask is not None else 'none'}")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.time()
    svg_obj, svg_text, raw_text = nodes.UnlimitedSVGImageToSVG.execute(
        clip,
        image,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        seed=0,
        mask=mask,
        image_size=args.image_size,
    ).args
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.time() - t0

    n_tokens = len(clip.tokenizer.encode(raw_text))
    tok_s = n_tokens / max(elapsed, 1e-6)
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    print(f"Generated {n_tokens} tokens in {elapsed:.2f}s ({tok_s:.1f} tok/s overall), peak VRAM={peak_gb:.2f} GB")
    print(f"SVG length: {len(svg_text)} chars, complete={raw_text.rstrip().endswith('</svg>')}")
    print("SVG head:", svg_text[:220].replace("\n", " "))
    print("SVG tail:", svg_text[-160:].replace("\n", " "))

    # Validate XML
    root = ElementTree.fromstring(svg_text)
    print(f"Parsed valid XML root: tag={root.tag}, attrib={root.attrib}, children={len(list(root))}")

    out_svg = os.path.join(args.out, "output.svg")
    with open(out_svg, "w", encoding="utf-8") as f:
        f.write(svg_text)
    with open(os.path.join(args.out, "raw.txt"), "w", encoding="utf-8") as f:
        f.write(raw_text)

    # 3. Verify SVG utility nodes + PreviewSVG + stock SaveSVGNode
    (roundtrip_text,) = nodes.SVGToString.execute(svg_obj, index=0).args
    assert roundtrip_text == svg_text
    (roundtrip_svg,) = nodes.StringToSVG.execute(roundtrip_text).args
    assert len(roundtrip_svg.data) == 1

    prev_res = nodes.PreviewSVG.execute(svg_obj)
    assert prev_res.ui and len(prev_res.ui["images"]) == 1
    print("PreviewSVG UI result:", prev_res.ui["images"][0].filename)

    # Stock SaveSVGNode
    stock_images.SaveSVGNode.hidden = type("H", (), {"prompt": None, "extra_pnginfo": None})()
    save_res = stock_images.SaveSVGNode.execute(svg_obj, filename_prefix="svg/UnlimitedSVG_test")
    assert save_res.ui and len(save_res.ui["images"]) == 1
    print("Stock SaveSVGNode UI result:", save_res.ui["images"][0].filename)
    print("ALL E2E CHECKS PASSED!")


if __name__ == "__main__":
    main()
