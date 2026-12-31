# 10 — Character Consistency

[Workflow index](README.md) · [Project README](../../README.md) · [Example gallery](../examples/10_character_consistency.md) · [Workflow JSON](../../workflows/10_character_consistency.json)

## Purpose

Generate a different action or scene for a canonical character using two references.

## Inputs and steps

Saved image placeholders: `scene.jpg`, `subject.jpg`. A scene/pose photograph plus a canonical character photo.

Load scene.jpg and subject.jpg. Scene Reference supplies the desired action/settings, subject masks emphasize body and then face/hair (last priority). Chain Scene then Subject. Prompt Creator in create_from_image_i2i, full analysis and thinking enabled, describes the same character in the new scene. Feed created_prompt and the unchanged chain to Edit. Target Latent takes the scene dimensions and empty content.

## Saved settings

| Component | Selection |
| --- | --- |
| Diffusion model | `moodyKrea2Mix_v3-Global-FP8.safetensors` |
| Text encoder | `qwen3VL4BAbliteratedComfyui_FP8.safetensors` |
| VAE | `qwen_image_vae.safetensors` |
| Enabled LoRA(s) | `Krea2/krea2_identity_edit_v2.safetensors` (1) |
| SAM checkpoint | `sam3.1_multiplex_fp16.safetensors` |
| Sampler | 8 steps, CFG 1, euler / beta, denoise 1 |
| Sampler seed | 11980427 (fixed) |
| Prompt Creator | `create_from_image_i2i`, full analysis, thinking true, max tokens 4096, temperature 0.25, top_p 0.9 |
| Target Latent | `from_image`, `empty` content |
| Reference Scene Reference | VAE/RoPE Boost -1, contain, outside; Vision visual, weight 1, resize true |
| Reference Subject Reference | VAE/RoPE Boost 2, contain, inside; Vision visual, weight 1, resize true |
| Edit isolation | false |

These settings are from the JSON, not universal requirements or independently reproduced results.

## Related nodes

[Mask](../nodes/mask.md) · [Reference](../nodes/reference.md) · [Target Latent](../nodes/target_latent.md) · [Edit Prompt Creator](../nodes/edit_prompt_creator.md) · [Edit](../nodes/edit.md) · [LoRA Stack](../nodes/lora_stack.md)
