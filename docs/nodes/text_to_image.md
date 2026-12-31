# Krea2 CcC Text To Image

[Node index](README.md) · [Workflow index](../workflows/README.md) · [Source](../../ccc_krea2/t2i.py)

Native Krea2 text-to-image helper. Produces positive and negative conditioning and an empty SD3-compatible latent. A compatible model and CLIP must be provided; decoding is external.

| Input or control | Meaning (default) |
| --- | --- |
| `model`, `clip` | Krea2 MODEL, compatible Qwen CLIP |
| `prompt` | Positive text |
| `dimensions` | preset / fixed (preset) |
| `aspect_ratio` | 1:1, 4:3, 3:4, 3:2, 2:3, 16:9, 9:16 (1:1) |
| `megapixels` | 1–4, step 0.01 (1; 1024² pixel units) |
| `width`, `height` | 1024–2048, step 16 (1024) |
| `batch_size` | 1–64 (1) |
| `negative_prompt` (optional) | Text-only negative prompt (empty) |
| `prompt_augmentation` (optional) | Positive LoRA triggers |
| `references` (optional) | Qwen Vision entries from Reference |

Preset geometry respects feasible bounds and /16 alignment, fixed values validate and align. T2I consumes Vision entries only, so it does not use Edit's spatial VAE/RoPE or its regional patch-mask runtime. Visual retains image rows; Semantic removes them after encoding; no prompt description is generated. Use a Vision-enabled Reference if image guidance is needed.

**Outputs:** `model` (MODEL), `positive`, `negative` (CONDITIONING), `latent` (LATENT), `t2i_info` (STRING). Connect the first four to your sampler, then VAE Decode. [Workflow 01](../workflows/01_creative_generation.md) demonstrates pure T2I with optional Prompt Creator.
