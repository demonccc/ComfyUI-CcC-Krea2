# 04 — Outpainting & Reframing

[Workflow index](README.md) · [Project README](../../README.md) · [Example gallery](../examples/04_outpainting_reframing.md) · [Workflow JSON](../../workflows/04_outpainting_reframing.json)

## Purpose

Expand a photograph beyond its original borders.

## Inputs and steps

Saved image placeholders: `source.jpg`. A photograph with areas that can be naturally extended.

Load source.jpg. Paint Prepare adds left 288, top 160, right 288 and bottom 224 pixels; edge fill, mask grow 100 and Gaussian sigma 30 in both directions. It generates the expansion mask without SAM. Paint's prompt asks to extend the original photograph seamlessly. Sample, decode and restore the requested expanded canvas.

## Saved settings

| Component | Selection |
| --- | --- |
| Diffusion model | `moodyKrea2Mix_v3-Global-FP8.safetensors` |
| Text encoder | `qwen3VL4BAbliteratedComfyui_FP8.safetensors` |
| VAE | `qwen_image_vae.safetensors` |
| Enabled LoRA(s) | `Krea2/krea2_anypaint_rank32.safetensors` (1) |
| Sampler | 8 steps, CFG 1, euler / simple, denoise 1 |
| Sampler seed | 589415 (fixed) |
| Paint Prepare | edge fill; expansion L/T/R/B 288/160/288/224; grow 100; gaussian_sigma 30, both |
| Paint patch / K/V cache | true / true |

These settings are from the JSON, not universal requirements or independently reproduced results.

## Related nodes

[Paint Prepare](../nodes/paint_prepare.md) · [Paint](../nodes/paint.md) · [Paint Restore](../nodes/paint_restore.md) · [LoRA Stack](../nodes/lora_stack.md)
