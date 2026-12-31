# 05 — Inpainting Edit

[Workflow index](README.md) · [Project README](../../README.md) · [Example gallery](../examples/05_inpainting_edit.md) · [Workflow JSON](../../workflows/05_inpainting_edit.json)

## Purpose

Remove or regenerate a specific selected region of a photograph.

## Inputs and steps

Saved image placeholders: `source.jpg`. A photograph with a subject or region you wish to remove.

Load source.jpg. SAM's saved query selects the woman on the right; change the query or supply a manual mask for your target. Paint Prepare uses neutral fill, hole fill, grow 5, Gaussian sigma 20 outside; no expansion. Paint asks to reconstruct the selected area naturally. Decode and restore using the matching geometry.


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
