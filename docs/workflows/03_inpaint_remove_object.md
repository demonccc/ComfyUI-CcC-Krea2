# 03 — Inpaint Remove Object — background and appearance replacement

[Workflow index](README.md) · [Project README](../../README.md) · [Example gallery](../examples/03_inpaint_remove_object.md) · [Workflow JSON](../../workflows/03_inpaint_remove_object.json)

## Purpose

The saved graph regenerates the background and selected appearance regions around a subject; despite its filename, it is not a generic single-object removal preset.

## Inputs and steps

Saved image placeholders: `subject.jpg`. A subject photo with separate background and recognizable hair/clothing.

Load subject.jpg. SAM selects the person with inversion, then adds outfit/accessory and hair masks to the union. Paint Prepare receives the final union mask and source image. The saved Paint prompt asks for an enchanted forest, silver hair and elven clothing. Inspect the union carefully: selected hair/clothing can also change, not just background. Paint Prepare feeds Paint and the sampler; decode and restore.

## Saved settings

| Component | Selection |
| --- | --- |
| Diffusion model | `moodyKrea2Mix_v3-Global-FP8.safetensors` |
| Text encoder | `qwen3VL4BAbliteratedComfyui_FP8.safetensors` |
| VAE | `qwen_image_vae.safetensors` |
| Enabled LoRA(s) | `Krea2/krea2_anypaint_rank32.safetensors` (1) |
| SAM checkpoint | `sam3.1_multiplex_fp16.safetensors` |
| Sampler | 8 steps, CFG 1, euler / simple, denoise 1 |
| Sampler seed | 589418 (fixed) |
| Paint Prepare | white fill; expansion L/T/R/B 0/0/0/0; grow 15; gaussian_sigma 20, outside |
| Paint patch / K/V cache | true / true |

These settings are from the JSON, not universal requirements or independently reproduced results.

## Related nodes

[Mask](../nodes/mask.md) · [Paint Prepare](../nodes/paint_prepare.md) · [Paint](../nodes/paint.md) · [Paint Restore](../nodes/paint_restore.md) · [LoRA Stack](../nodes/lora_stack.md)
