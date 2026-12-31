# Krea2 CcC Paint

[Node index](README.md) · [Workflow index](../workflows/README.md) · [Source](../../ccc_krea2/modular_nodes/paint_node.py)

Consumes [Paint Prepare](paint_prepare.md) context and builds conditioning for AnyPaint-style inpaint/outpaint. Qwen receives a neutralized reference as Picture 1; optional outfit_reference adds Picture 2. The prepared spatial appearance reference is attached to conditioning; a separate registered t=0 runtime supports optional K/V caching.

**Required:** `model` (MODEL), `clip` (CLIP), `paint_context` (KREA2_PAINT_CONTEXT), `positive_prompt` (STRING, default empty-background continuation instruction), `apply_krea2_paint_patch` (true), `kv_cache` (true).

**Optional:** `prompt_augmentation` from LoRA Stack with Prompt, `outfit_reference` (IMAGE, a second Qwen image, not an additional spatial appearance latent).

**Outputs:** `patched_model` (MODEL), `positive`, `negative` (CONDITIONING), `paint_info` (STRING).

Use compatible Paint/AnyPaint weights and connect the latent from Paint Prepare to the sampler, then VAE Decode and [Paint Restore](paint_restore.md). The source prompt and mask define the intended edit; inspect the result instead of assuming fidelity. [Workflow 06](../workflows/06_inpaint_outfit_transfer.md).
