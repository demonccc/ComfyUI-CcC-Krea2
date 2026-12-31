# Krea2 CcC Edit Prompt Creator

[Node index](README.md) · [Workflow index](../workflows/README.md) · [Source](../../ccc_krea2/modular_nodes/edit_prompt_creator_node.py)

Generates a Krea2 prompt using the same compatible multimodal Qwen CLIP. It forwards the reference chain unchanged; there is no separate reference_edit_image input.

| Input or control | Meaning (default) |
| --- | --- |
| `clip` | Qwen-compatible CLIP |
| `mode` | enhance_t2i (default), enhance_i2i, create_from_image_t2i, create_from_image_i2i, create_from_theme_t2i, create_from_theme_i2i, none |
| `image_analysis_mode` | full / masked (full) |
| `instructions` | Free-form task (empty; except image-based mode with images, a task is required) |
| `thinking` | Request explicit analysis and final prompt sections (false) |
| `max_tokens` | 32–32768, step 32 (512) |
| `temperature` | 0.01–2, step 0.05 (0.25) |
| `top_p` | 0–1, step 0.05 (0.90) |
| `seed` | Generation seed, 0 to 2^64-1 (0) |
| `references` (optional) | Ordered chain |

Enhance enriches text without analyzing images. Create from image analyzes sources; create from theme invents a scene, and none relies on your own instructions. The latter modes can read the original sources (including image-only entries) once in order. Full analyzes original pixels; masked uses numerical patch visibility and does not modify the chain or disable Edit masking. The node remaps image references to actual Edit Vision slots. Analysis-only sources must be described in words.

Thinking requests structured ANALYSIS and FINAL PROMPT from a single generation, not a native Qwen thinking switch. Missing required sections produce an error report (inspect creator_info and thinking). No second generation. The max_tokens budget is shared between sections; EOS can stop early. There is no editable system_prompt control.

**Outputs:** `created_prompt` (STRING), `references` (KREA2_REFERENCE_CHAIN), `creator_info` (STRING), `thinking` (STRING). Connect created_prompt to Edit.positive_prompt or T2I.prompt and forward references when needed. [Workflow 01](../workflows/01_creative_generation.md), [workflow 10](../workflows/10_character_consistency.md).
