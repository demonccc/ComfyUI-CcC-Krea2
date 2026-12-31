# 11 — Scene Composition

[Workflow index](README.md) · [Project README](../../README.md) · [Example gallery](../examples/11_scene_composition.md) · [Workflow JSON](../../workflows/11_scene_composition.json)

## Purpose

Combine visual sources into a single coherent new scene with a separate subject reference.

## Inputs and steps

Saved image placeholders: `scene.jpg`, `subject.jpg`, `environment_2.jpg`, `props_lighting.jpg`. Three environment/prop/lighting images plus a separate subject photo.

Load scene.jpg, environment_2.jpg, props_lighting.jpg and subject.jpg. Three Layout Cells form a 1×3 moodboard via Layout Composer (1536×1024, padding 16, gap 8, white). The moodboard becomes Scene Reference, followed by Subject Reference. Target Latent uses the composed sheet dimensions and empty content. Prompt Creator in create_from_image_i2i, full analysis and thinking enabled, asks for one photographic scene rather than a collage. Forward its prompt and chain to Edit.

## Saved settings

| Component | Selection |
| --- | --- |
| Diffusion model | `moodyKrea2Mix_v3-Global-FP8.safetensors` |
| Text encoder | `qwen3VL4BAbliteratedComfyui_FP8.safetensors` |
| VAE | `qwen_image_vae.safetensors` |
| Enabled LoRA(s) | `Krea2/krea2_identity_edit_v2.safetensors` (1) |
| Sampler | 8 steps, CFG 1, euler / beta, denoise 1 |
| Sampler seed | 11980427 (fixed) |
| Prompt Creator | `create_from_image_i2i`, full analysis, thinking true, max tokens 4096, temperature 0.25, top_p 0.9 |
| Target Latent | `from_image`, `empty` content |
| Reference Scene Reference | VAE/RoPE Boost 0, contain, outside; Vision visual, weight 1, resize true |
| Reference Subject Reference | VAE/RoPE Boost 1, contain, inside; Vision visual, weight 1, resize true |
| Edit isolation | false |

These settings are from the JSON, not universal requirements or independently reproduced results.

## Related nodes

[Layout Cell](../nodes/layout_cell.md) · [Layout Composer](../nodes/layout_composer.md) · [Reference](../nodes/reference.md) · [Target Latent](../nodes/target_latent.md) · [Edit Prompt Creator](../nodes/edit_prompt_creator.md) · [Edit](../nodes/edit.md) · [LoRA Stack](../nodes/lora_stack.md)
