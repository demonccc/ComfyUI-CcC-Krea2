# Krea2 CcC Lora Stack

[Node index](README.md) · [Workflow index](../workflows/README.md) · [Source](../../ccc_krea2/lora.py)

Loads up to five MODEL-only LoRAs sequentially; does not modify CLIP.

**Required:** `model` (MODEL), and for each slot i = 1…5: `lora_i_enabled` (false), `lora_i_name` (None), `lora_i_strength` (-10 to +10, step 0.05, default 1). Disabled slots, None and zero strength are skipped.

**Output:** `model` (MODEL). Use compatible Krea2 LoRAs and connect to Edit, Paint or T2I. For trigger text use [Lora Stack with Prompt](lora_stack_with_prompt.md).
