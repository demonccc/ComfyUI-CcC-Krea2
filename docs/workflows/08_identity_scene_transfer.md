# 08 — Identity & Scene Transfer

[Workflow index](README.md) · [Project README](../../README.md) · [Example gallery](../examples/08_identity_scene_transfer.md) · [Workflow JSON](../../workflows/08_identity_scene_transfer.json)

## Purpose

Replace the person in a scene with the identity from a separate subject photo.

## Inputs and steps

Saved image placeholders: `scene.jpg`, `subject.jpg`. A scene with a clear target person and a separate identity photo.

Load scene.jpg and subject.jpg. The scene mask reduces influence from face, hair and clothing; subject masks emphasize person and face/hair/clothing at higher priority. Chain Scene Reference then Subject Reference. Target Latent takes scene dimensions and empty content. Edit's direct prompt requests the subject's identity and scene pose/environment. Reference isolation is enabled in the saved graph.

## Saved settings

| Component | Selection |
| --- | --- |
| Diffusion model | `moodyKrea2Mix_v3-Global-FP8.safetensors` |
| Text encoder | `qwen3VL4BAbliteratedComfyui_FP8.safetensors` |
| VAE | `hdrVAEAnimaKrea2QWEN_fp32.safetensors` |
| Enabled LoRA(s) | `Krea2/krea2_identity_edit_v2.safetensors` (1) |
| SAM checkpoint | `sam3.1_multiplex_fp16.safetensors` |
| Sampler | 8 steps, CFG 1, er_sde / simple, denoise 1 |
| Sampler seed | 11980427 (fixed) |
| Target Latent | `from_image`, `empty` content |
| Reference Scene Reference | VAE/RoPE Boost 4, contain, inside; Vision visual, weight 1, resize false |
| Reference Subject Reference | VAE/RoPE Boost 0, contain, inside; Vision visual, weight 2, resize false |
| Edit isolation | true |

These settings are from the JSON, not universal requirements or independently reproduced results.

## Related nodes

[Mask](../nodes/mask.md) · [Reference](../nodes/reference.md) · [Target Latent](../nodes/target_latent.md) · [Edit](../nodes/edit.md) · [LoRA Stack](../nodes/lora_stack.md)
