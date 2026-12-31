# Krea2 CcC Mask

[Node index](README.md) · [Workflow index](../workflows/README.md) · [Source](../../ccc_krea2/modular_nodes/mask_node.py)

Builds a union mask for Paint and an ordered regional attention chain for Reference.

| Input or control | Meaning (default) |
| --- | --- |
| `image` | Original source IMAGE |
| `source` | sam3 / mask (sam3) |
| `prompt` | SAM text query (face) |
| `boost` | -10 to +10, step 0.1 (0) |
| `confidence` | SAM threshold, 0–1, step 0.05 (0.5) |
| `composite_color` | RGB hex color (#000000) |
| `invert` | Invert selected mask before combining (false) |
| `unload_sam_model` | Targeted SAM unload (false) |
| `mask` (optional) | External MASK, required for source=mask |
| `sam_model`, `sam_clip` (optional) | SAM checkpoint sockets, required for source=sam3 |
| `previous_mask_attention` (optional) | Earlier regions on the same image geometry |

For SAM, use a recent ComfyUI with native SAM3_Detect and the [Comfy-Org SAM 3.1 checkpoint](https://huggingface.co/Comfy-Org/sam3.1), e.g. sam3.1_multiplex_fp16.safetensors under models/checkpoints. Feed its own MODEL and CLIP via CheckpointLoaderSimple, not the Krea2 model/CLIP. Native detection uses two refinement iterations. For manual masks, choose mask and connect a same-sized MASK. Chain the original image and previous mask_attention; enable unloading only after all dependent SAM processing.

| Output | Meaning |
| --- | --- |
| `image` (IMAGE) | Unchanged input |
| `mask` (MASK) | Union of all selected regions (after inversion) |
| `mask_attention` (KREA2_MASK_CHAIN) | Ordered masks with absolute Boost; last overlapping region wins |
| `composite_image` (IMAGE) | Rendered color preview, -10 fully colored, -5 half, 0 through +10 unchanged |
| `info` (STRING) | Source, region count and Boost diagnostics |

For Paint, connect image and union mask to [Paint Prepare](paint_prepare.md). For Edit, connect unchanged image to [Reference](reference.md) and mask_attention to its matching input. Composite pixels are intentionally altered; do not use them for numeric Vision masking. [Masking details](vision_masking.md).
