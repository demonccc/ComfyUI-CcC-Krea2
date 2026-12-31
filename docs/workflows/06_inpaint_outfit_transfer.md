# 06 — Inpaint Outfit Transfer

[Workflow index](README.md) · [Project README](../../README.md) · [Example gallery](../examples/06_inpaint_outfit_transfer.md) · [Workflow JSON](../../workflows/06_inpaint_outfit_transfer.json)

## Purpose

Replace the selected clothing region while retaining the rest of the source as much as possible.

## Inputs and steps

Saved image placeholders: `source.jpg`, `outfit.jpg`. A source portrait/full-body photo and a clear photograph of the desired outfit.

Load source.jpg and outfit.jpg. SAM selects clothing/outfit in the source (Boost -10; Paint uses the union mask rather than signed Boost). Paint Prepare uses neutral fill, hole fill, grow 5 and Gaussian sigma 20 outside. Paint receives outfit.jpg on outfit_reference (Picture 2) and the prepared source as Picture 1. Sample, decode and restore.


**Compatibility note:** the saved graph retains an additional legacy `generated_mask` connection on Paint Restore. The current public Restore signature takes only decoded image and paint_geometry; if ComfyUI reports a stale socket, reconnect those two current inputs locally. The committed JSON has not been edited.

## Saved settings

| Component | Selection |
| --- | --- |
| Diffusion model | `moodyKrea2Mix_v3-Global-FP8.safetensors` |
| Text encoder | `qwen3VL4BAbliteratedComfyui_FP8.safetensors` |
| VAE | `qwen_image_vae.safetensors` |
| Enabled LoRA(s) | `Krea2/krea2_anypaint_rank32.safetensors` (1) |
| SAM checkpoint | `sam3.1_multiplex_fp16.safetensors` |
| Sampler | 8 steps, CFG 1, euler / simple, denoise 1 |
| Sampler seed | 384952408973795 (randomize) |
| Paint Prepare | neutral fill; expansion L/T/R/B 0/0/0/0; grow 5; gaussian_sigma 20, outside |
| Paint patch / K/V cache | true / true |

These settings are from the JSON, not universal requirements or independently reproduced results.

## Related nodes

[Mask](../nodes/mask.md) · [Paint Prepare](../nodes/paint_prepare.md) · [Paint](../nodes/paint.md) · [Paint Restore](../nodes/paint_restore.md) · [LoRA Stack](../nodes/lora_stack.md)
