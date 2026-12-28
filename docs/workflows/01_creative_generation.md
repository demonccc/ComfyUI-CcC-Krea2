# 01 — Creative Generation

[← Workflow Gallery](README.md) · [View generated examples](01_creative_generation_examples.md) · [Download workflow JSON](../../workflows/01_creative_generation.json)

## Purpose

Create original images from a **short text idea**, without any source image or inspiration photograph. The optional Qwen-based Prompt Creator can expand that idea into a richer prompt before Krea2 generates the image.

## How it works

1. Enter a concise concept in **Krea2 CcC Prompt Creator**, using `enhance_t2i`.
2. Qwen expands that idea into a prompt and provides an optional thinking/debug output for inspection.
3. The generated prompt goes into **Krea2 CcC Text To Image**.
4. Krea2 builds text conditioning and an empty latent at the selected resolution.
5. The sampler generates an image, the VAE decodes it, and SaveImage writes the output.

No input IMAGE or Visual/Vision Reference is required. The optional LoRA Stack is disabled in this example. The Prompt Creator may be bypassed by supplying a prompt directly to Text To Image.

## Example gallery

See **[six categories and sixteen generated examples](01_creative_generation_examples.md)**: Comic, Anime, Photography, Sci-Fi, Nature and 3D. Each category includes its original short prompt and linked outputs.

## Current checked-in settings

| Component | Selection |
|---|---|
| Diffusion model | `moodyKrea2Mix_v3-Global-FP8.safetensors` |
| Text encoder | `qwen3VL4BAbliteratedComfyui_FP8.safetensors` |
| VAE | `qwen_image_vae.safetensors` |
| Prompt Creator | `enhance_t2i`, thinking enabled |
| Optional LoRAs | Disabled |
| Output preset | 3:2, 1.5 MP |
| Sampling | Euler, beta scheduler, 8 steps, CFG 1 (as saved in JSON) |

These are the settings saved in the example JSON, not requirements for every use. Output may vary with models, seeds, prompts and environment.

## Workflow layout

The JSON preserves the author's node and group positions: Krea2 models, optional LoRAs, T2I, sampling, decode/output and prompt enhancement.

## Documentation notes

The example results are provided by the project author. The original short prompts are documented, but generated expanded prompts and per-result seeds are not provided; do not infer identical seeds or deterministic equivalence among the samples.

[← Examples](01_creative_generation_examples.md) · [← Workflow Gallery](README.md)
