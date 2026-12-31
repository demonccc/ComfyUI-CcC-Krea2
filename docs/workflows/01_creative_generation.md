# 01 — Creative Generation

[Workflow index](README.md) · [Project README](../../README.md) · [Example gallery](../examples/01_creative_generation.md) · [Workflow JSON](../../workflows/01_creative_generation.json)

## Purpose

Generate original images from short ideas without a reference image.

## Inputs and steps

Saved image placeholders: None. No input image is needed.

Enter an idea in Prompt Creator's instructions (enhance_t2i). Its created_prompt feeds Text To Image; all five LoRA slots are disabled. Text To Image supplies native conditioning and an empty 3:2, 1.5 MP latent to the sampler. Decode and save the output. To bypass Qwen text generation, disconnect both Prompt Creator links (prompt and references) and enter your own prompt in Text To Image.

## Saved settings

| Component | Selection |
| --- | --- |
| Diffusion model | `moodyKrea2Mix_v3-Global-FP8.safetensors` |
| Text encoder | `qwen3VL4BAbliteratedComfyui_FP8.safetensors` |
| VAE | `qwen_image_vae.safetensors` |
| Enabled LoRA(s) | None |
| Sampler | 8 steps, CFG 1, euler / beta, denoise 1 |
| Sampler seed | 76142 (fixed) |
| Prompt Creator | `enhance_t2i`, full analysis, thinking true, max tokens 4096, temperature 0.25, top_p 0.9 |
| Output preset | 3:2, 1.5 MP (1536 × 1024) |

These settings are from the JSON, not universal requirements or independently reproduced results.

## Related nodes

[Edit Prompt Creator](../nodes/edit_prompt_creator.md) · [Text To Image](../nodes/text_to_image.md) · [LoRA Stack](../nodes/lora_stack.md)
