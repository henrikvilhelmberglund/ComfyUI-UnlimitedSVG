# ComfyUI-UnlimitedSVG

Native ComfyUI implementation of **[Baidu Unlimited-SVG](https://github.com/baidu/Unlimited-SVG)** (*Unlimited SVG Works: Trace On — Projection of Visual Worlds into SVG-Anything*): redraw any raster image — illustrations, diagrams, charts, CAD drawings, icons, UI layouts, or photos — into structured, editable, semantic **SVG** directly inside ComfyUI.

- **Zero extra dependencies.** Pure PyTorch and ComfyUI core (`tokenizers`, `Pillow`, `safetensors`) — no `transformers`, `torchvision`, `einops`, `addict`, `easydict`, `accelerate`, `huggingface_hub`, `flash-attn`, or `vllm` required.
- **Stock ComfyUI loader & types.** Hooks ComfyUI's stock **Load CLIP** (`CLIPLoader`) non-destructively (auto-detecting Unlimited-SVG checkpoints in `models/text_encoders`), runs with full `ModelPatcher` VRAM offloading alongside Flux / SDXL / Qwen-Image models, works with stock **Generate Text**, and outputs ComfyUI's built-in `SVG` type directly to stock **Save SVG**.
- **Single self-contained checkpoint.** DeepEncoder + DeepSeek-V2 MoE weights + embedded tokenizer all live in one `unlimited_svg_bf16.safetensors` file (6.21 GB, **~0.36 s load**).
- **Low VRAM & fast.** Query-chunked SAM-ViT-B global relative-position attention cuts 2048×2048 vision encoder peak VRAM by ~6 GB (bit-exact `cos = 1.000000` vs unchunked), and a zero-sync batched `bmm` MoE decode path runs at **~150 tok/s** (including 2048×2048 DeepEncoder prefill) in **7.24 GB peak VRAM** on an RTX 5090.

## Install

Clone into `ComfyUI/custom_nodes` and restart ComfyUI:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Nynxz/ComfyUI-UnlimitedSVG
```

## Model Weights

Download the single self-contained ComfyUI checkpoint (`unlimited_svg_bf16.safetensors`, 6.21 GB BF16, **~0.36 s load**, includes embedded tokenizer, MIT license) from **[nynxz/Unlimited-SVG](https://huggingface.co/nynxz/Unlimited-SVG)**:

```
https://huggingface.co/nynxz/Unlimited-SVG/resolve/main/text_encoders/unlimited_svg_bf16.safetensors
```

Place it in `ComfyUI/models/text_encoders/` and load it with ComfyUI's stock **Load CLIP** (`CLIPLoader`) node (any `type` setting works — Unlimited-SVG is auto-detected from its weights).

### Converting from Upstream Weights

To build `unlimited_svg_bf16.safetensors` yourself from **[baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG)** (`model-00001-of-000001.safetensors` + `tokenizer.json`):

```bash
python scripts/convert.py \
  --input model-00001-of-000001.safetensors \
  --tokenizer tokenizer.json \
  --output ComfyUI/models/text_encoders/unlimited_svg_bf16.safetensors
```

This stacks the 64 experts per MoE layer into ComfyUI `MoEExperts` 3D banks (2,710 → 620 tensors, ~14× faster load), strips the unused CLIP `patch_embedding` tensor, and embeds the compressed tokenizer (~1.9 MB) inside the `.safetensors` file.

## Workflow

Drag **[example_workflows/unlimited_svg_image_to_svg.json](example_workflows/unlimited_svg_image_to_svg.json)** into ComfyUI (or replace `Load Image` with any image generation pipeline):

```
[Load / Generate Image]
   │ IMAGE    │ MASK (optional alpha)
   ▼          ▼
[Load CLIP]  (unlimited_svg_bf16.safetensors)
   │ CLIP
   ▼
[Unlimited-SVG Image to SVG]
   │ svg (SVG)               │ svg_text (STRING)
   ▼
[Preview SVG] ──► [Save SVG] (ComfyUI stock SaveSVGNode)
```

## Nodes (`image/svg`)

Image to SVG, Layered Image to SVG and Refine Region show a **live preview** of the SVG being generated on the node, updated as each element is drawn (up to 10 times a second). If it goes wrong, press Cancel and queue again with another seed.

### Unlimited-SVG Image to SVG (`UnlimitedSVG_ImageToSVG`)
`CLIP` + `IMAGE` (+ optional `MASK`) → `SVG`, `STRING` (`svg_text`), `STRING` (`raw_text`)
- Composites RGBA alpha and/or ComfyUI `MASK` onto white, pads to a centered gray `2048×2048` canvas with bicubic resampling (bit-exact parity with Baidu's `infer_hf.py`), encodes with DeepEncoder (1,057 visual tokens), and decodes structured SVG with the DeepSeek-V2 MoE LLM.
- **Temperature guidance** (from upstream Baidu recommendations):
  - `0.0` (default, deterministic greedy): diagrams, charts, CAD, logos, icons, UI, and text.
  - `0.5–0.8` (sampled): natural scenes and photos, to avoid repetitive loops and encourage varied strokes.
- `max_tokens`: up to `32,768` (default `30,000`, `step = 1`, auto-clamped to remaining 32,768 context after visual/prompt prefix; complex illustrations frequently exceed 10,000 tokens).
- `auto_close_svg` (advanced, default `True`): if generation hits `max_tokens` before `</svg>`, cleanly trims any partial trailing tag and closes open XML elements so the output remains valid, renderable SVG.
- `crop_to_aspect` (advanced, default `False`): adjusts the root `<svg>` `viewBox`, `width`, and `height` to the input image's original aspect ratio, removing square letterbox margins without altering paths.
- `stop_degenerate` (advanced, default `True`): stops early when decoding gets stuck in a repetition loop or starts repainting the page over the drawing, and keeps what was drawn before.
- `continue_from` (optional `STRING`): SVG markup to continue instead of starting over, e.g. a previous `svg_text` cut right before the element to redo. A complete SVG continues after its last element. Only the remainder is generated, so retrying a part with new seeds is fast.
  - To redo a single part, empty its group and put `<!--redo-->` inside, e.g. `<g id="hair-front"><!--redo--></g>`: only that group is regenerated and everything after it is kept. The model names its groups (`eye`, `hair-front`, `raised-arm`, ...), so parts are easy to find in `svg_text`. One marker per run; chain runs to redo several parts. If the part is a reusable symbol in `<defs>` placed with `<use href="#...">`, replace the `<use>` element with the marker group instead: a symbol is drawn in its own coordinates before its placement is known, so redoing it in `<defs>` lands it in the wrong place.

### Unlimited-SVG Layered Image to SVG (`UnlimitedSVG_LayeredImageToSVG`)
`CLIP` + `IMAGE` + `MASK` (`subject`) → `SVG` (stacked), `STRING`, `SVG` (`background`), `SVG` (`subject_svg`)
- Vectorizes the background and the subject separately and stacks them. The subject is drawn on plain grey, so the model reads it on its own (e.g. a face it would otherwise merge into the background); the background is drawn with the subject filled in from its surroundings.
- `subject` is any mask of the subject (1 = subject); soft masks work. With ComfyUI's built-in nodes: put a BiRefNet model in `models/background_removal`, then **Load Background Removal Model** → **Remove Background** (with the same image) → `subject`. **SAM3 Detect** (text-prompted segmentation) or the mask editor work too.
- In the stacked SVG the subject is group `id="subject"`; both layers are also output alone. Underneath its shapes the subject layer carries a backing of the image's own colours inside the mask (`id="subject-backing"`, smooth traced regions of a 16-colour palette), so anything the model left uncovered (seams between shapes, or a part it misread and skipped, e.g. a face) shows the subject instead of the background. Turn off `fill_gaps` (advanced) to leave it out: it adds ~10 KB for flat drawings, ~100-150 KB for detailed images.

### Unlimited-SVG Refine Region (`UnlimitedSVG_RefineRegion`)
`CLIP` + `IMAGE` + `SVG` (+ optional `MASK` `region`) → `SVG`, `STRING` (`svg_text`)
- Redraws part of an SVG. Connect the same model and image and the SVG made from them (e.g. Image to SVG → `svg`).
- `method`:
  - `redo part`: regenerates one SVG part (group, or a placed `<use>` symbol) in place, keeping everything else. Best for wrong or incomplete parts (e.g. bangs drawn as outlines only). The SVG's parts are **listed on the node** after a run, indented by nesting with shape counts; click one (this sets `part` and `method`) and queue again. Without a choice and without a `region`, the node only lists the parts. Alternatively paint over the part and connect the mask to `region` (with `part` = 0): the part under the paint is picked (or a run of shapes in flat drawings).
  - `zoom`: crops a square around the painted `region` (`context` × its size, default 3), vectorizes the crop, and draws it over the SVG. The model sees the whole image as only 32×32 tokens, so small features like eyes get about 2–3 tokens; zooming in gives them many more. With `edges` = `clean` (default) only the redrawn shapes lying mostly under the paint are kept, whole, so every edge is a crisp shape edge; `feathered` blends the whole crop in through a soft-edged ellipse (`feather`). Best for small or misread features (eyes, a face the model left out).
- Paint regions in Load Image's mask editor (right-click > Open in MaskEditor) and connect its `MASK`.
- `temperature` (default 0.6) and `seed` work as in Image to SVG; try a few seeds. Chain nodes to refine several parts.

### Preview SVG (`UnlimitedSVG_PreviewSVG`)
`SVG` → `SVG` (UI preview)
- Renders crisp vector SVGs directly inside the ComfyUI node UI via temporary files without writing to `output/`.

### SVG to String (`UnlimitedSVG_SVGToString`) / String to SVG (`UnlimitedSVG_StringToSVG`)
Convert between ComfyUI's native `SVG` type and UTF-8 `STRING` markup (for text editing, prompt chaining, or wiring stock **Generate Text** into **Save SVG**).

## Performance (RTX 5090, 2048×2048 BF16)

| Metric | Raw HF safetensors (2,710 tensors) | ComfyUI stacked + embedded tokenizer (620 tensors) |
|---|---|---|
| Model load | 5.67 s | **0.36 s** |
| Peak VRAM (2048×2048) | **7.24 GB** | **7.24 GB** |
| Overall speed (prefill + decode) | **~150 tok/s** | **~150 tok/s** |

## License

Code in this repository is licensed under the Apache License 2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). Baidu's Unlimited-SVG model weights and reference implementation are released under the MIT License.
