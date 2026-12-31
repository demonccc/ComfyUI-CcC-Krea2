# 09 — Outfit & Pose Transfer

[Workflow index](README.md) · [Project README](../../README.md) · [Example gallery](../examples/09_outfit_pose_transfer.md) · [Workflow JSON](../../workflows/09_outfit_pose_transfer.json)

## Purpose

Transfer identity from the subject photo into the outfit reference's pose, clothing and environment.

## Inputs and steps

Saved image placeholders: `subject.jpg`, `outfit.jpg`. A clear identity photo and an outfit photo with the desired pose and setting.

Load subject.jpg and outfit.jpg. The subject masks suppress its clothing and prioritize face/hair; outfit masks attenuate the person and prioritize clothing/accessories. Chain Outfit Reference first, then Subject Reference. Target Latent takes the outfit image dimensions (despite the stale Fixed 1024x1024 node title, its mode is from_image) and empty content. Edit's direct prompt requests replacement of the outfit photograph's person with the subject identity.

## Saved settings

| Component | Selection |
| --- | --- |
| Diffusion model | `moodyKrea2Mix_v3-Global-FP8.safetensors` |
| Text encoder | `qwen3VL4BAbliteratedComfyui_FP8.safetensors` |
| VAE | `hdrVAEAnimaKrea2QWEN_fp32.safetensors` |
| Enabled LoRA(s) | `Krea2/krea2_identity_edit_v2.safetensors` (1) |
| SAM checkpoint | `sam3.1_multiplex_fp16.safetensors` |
| Sampler | 8 steps, CFG 1, er_sde / beta, denoise 1 |
| Sampler seed | 718091441328260 (randomize) |
| Target Latent | `from_image`, `empty` content |
| Reference Outfit reference / garment fidelity | VAE/RoPE Boost 4, contain, inside; Vision visual, weight 2, resize false |
| Reference Subject Reference | VAE/RoPE Boost -10, contain, outside; Vision visual, weight 2, resize false |
| Edit isolation | true |

These settings are from the JSON, not universal requirements or independently reproduced results.

## Related nodes

[Mask](../nodes/mask.md) · [Reference](../nodes/reference.md) · [Target Latent](../nodes/target_latent.md) · [Edit](../nodes/edit.md) · [LoRA Stack](../nodes/lora_stack.md)
