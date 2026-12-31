# Krea2 CcC Lora Stack Sliders

[Node index](README.md) · [Workflow index](../workflows/README.md) · [Source](../../ccc_krea2/lora_loader.py)

MODEL-only slider alternative to [Lora Stack](lora_stack.md).

**Required:** `model` (MODEL), and for each slot i = 1…5: `lora_i_name` (None), `lora_i_enabled` (false), `lora_i_strength` (-10 to +10, step 0.05, default 0, slider). Zero strength causes no change.

**Output:** `model` (MODEL). Use valid filenames from ComfyUI's LoRA directory; CLIP is not patched.
