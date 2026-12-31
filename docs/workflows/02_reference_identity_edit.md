# 02 — Reference Identity Edit

[Workflow index](README.md) · [Project README](../../README.md) · [Example gallery](../examples/02_reference_identity_edit.md) · [Workflow JSON](../../workflows/02_reference_identity_edit.json)

## Purpose

Generate a new scene with the recognizable identity of a single source subject.

## Inputs and steps

Saved image placeholders: `subject.jpg`. A clear portrait or full-body photo of the intended subject; choose SAM queries that match the actual person.

Load subject.jpg. The SAM masks select the woman, then suppress outfit/accessories with Boost -10; the later mask overrides overlaps. Send the untouched source and the mask chain to Reference, and the source dimensions to Target Latent (empty content). Edit uses a prompt about running on a sandy beach, with different athletic clothing. Sample, decode and save.

## Saved settings

| Component | Selection |
| --- | --- |
| Diffusion model | `moodyKrea2Mix_v3-Global-FP8.safetensors` |
| Text encoder | `qwen3VL4BAbliteratedComfyui_FP8.safetensors` |
| VAE | `hdrVAEAnimaKrea2QWEN_fp32.safetensors` |
| Enabled LoRA(s) | `Krea2/krea2_identity_edit_v2.safetensors` (1) |
| SAM checkpoint | `sam3.1_multiplex_fp16.safetensors` |
| Sampler | 8 steps, CFG 1, euler / beta, denoise 1 |
| Sampler seed | 734029812736830 (randomize) |
| Target Latent | `from_image`, `empty` content |
| Reference 69 | VAE/RoPE Boost 0, contain, outside; Vision visual, weight 2, resize false |
| Edit isolation | false |

These settings are from the JSON, not universal requirements or independently reproduced results.

## Related nodes

[Mask](../nodes/mask.md) · [Reference](../nodes/reference.md) · [Target Latent](../nodes/target_latent.md) · [Edit](../nodes/edit.md) · [LoRA Stack](../nodes/lora_stack.md)
