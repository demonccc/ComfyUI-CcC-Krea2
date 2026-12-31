# Krea2 CcC Lora Stack with Prompt

[Node index](README.md) · [Workflow index](../workflows/README.md) · [Source](../../ccc_krea2/lora.py)

Applies five MODEL-only LoRA slots and optionally collects positive-prompt fragments.

**Required:** `model` (MODEL), and for each slot i = 1…5: `lora_i_enabled` (false), `lora_i_name` (None), `lora_i_strength` (-10 to +10, step 0.05, default 1), `lora_i_prompt_position` (append/prepend, default append), `lora_i_prompt` (empty). Optional `prompt_augmentation` accepts an existing augmentation chain.

**Outputs:** `model` (MODEL), `prompt_augmentation` (CCC_KREA2_PROMPT_AUGMENTATION). Connect both explicitly to [Edit](edit.md), [Paint](paint.md) or [Text To Image](text_to_image.md). The text augments the positive prompt, not CLIP weights or the negative branch.
