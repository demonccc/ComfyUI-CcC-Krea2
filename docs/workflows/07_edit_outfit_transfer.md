# 07 — Edit Outfit Transfer

[Workflow index](README.md) · [Project README](../../README.md) · [Example gallery](../examples/07_edit_outfit_transfer.md) · [Workflow JSON](../../workflows/07_edit_outfit_transfer.json)

## Purpose

Transfer clothing from a second reference while preserving the subject's pose and scene.

## Inputs and steps

Saved image placeholders: `subject.jpg`, `outfit.jpg`. A subject photo and an outfit reference with visible clothing details.

Load subject.jpg and outfit.jpg. Subject masks prioritize face/hair and suppress original clothing; outfit masks emphasize garments/accessories. Chain Subject Reference then Outfit Reference. Target Latent takes dimensions from the subject, with empty content. Edit's direct prompt asks to change only garments, shoes and accessories while retaining original posture, scene and identity.

## Saved settings

| Component | Selection |
| --- | --- |
| Diffusion model | `moodyKrea2Mix_v3-Global-FP8.safetensors` |
| Text encoder | `qwen3VL4BAbliteratedComfyui_FP8.safetensors` |
| VAE | `qwen_image_vae.safetensors` |
| Enabled LoRA(s) | `Krea2/krea2_identity_edit_v2.safetensors` (1) |
| SAM checkpoint | `sam3.1_multiplex_fp16.safetensors` |
| Sampler | 8 steps, CFG 1, euler / beta, denoise 1 |
| Sampler seed | 943518893282319 (randomize) |
| Target Latent | `from_image`, `empty` content |
| Reference Subject Reference | VAE/RoPE Boost 1, contain, inside; Vision visual, weight 1, resize false |
| Reference Outfit reference / garment fidelity | VAE/RoPE Boost 2, contain, outside; Vision visual, weight 1, resize false |
| Edit isolation | false |

These settings are from the JSON, not universal requirements or independently reproduced results.

## Related nodes

[Mask](../nodes/mask.md) · [Reference](../nodes/reference.md) · [Target Latent](../nodes/target_latent.md) · [Edit](../nodes/edit.md) · [LoRA Stack](../nodes/lora_stack.md)
