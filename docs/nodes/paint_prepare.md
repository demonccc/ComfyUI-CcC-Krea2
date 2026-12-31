# Krea2 CcC Paint Prepare

[Node index](README.md) · [Workflow index](../workflows/README.md) · [Source](../../ccc_krea2/modular_nodes/paint_prepare_node.py)

Prepares the image, optional mask, appearance reference, semantic reference and noise mask for Paint. Geometry uses native pixels without rescaling, with reversible alignment/padding or mask-guided crop. The working Paint canvas uses 1024–2048 per side and /16 alignment (smaller inputs are padded, not resized); explicit outpaint expansion errors if the expanded canvas exceeds the limit. Large inputs without outpainting may be cropped if the mask can fit.

| Input or control | Meaning (default) |
| --- | --- |
| `image`, `vae` | Source IMAGE and compatible VAE |
| `padding_fill` | edge / reflect / neutral / white (edge) |
| `outpaint_left`, `outpaint_top`, `outpaint_right`, `outpaint_bottom` | Expansion per side, 0–8192 step 16 (0; actual canvas limited) |
| `fill_holes` | Fill enclosed mask holes (false) |
| `mask_grow` | -256 to 256 pixels (0; negative shrinks) |
| `mask_blur_mode` | standard / gaussian_sigma (gaussian_sigma) |
| `mask_blur_amount` | 0–128 step 0.5 (0) |
| `mask_blur_direction` | outside / inside / both (outside) |
| `mask` (optional) | Pixels to regenerate; explicit expansion can generate its own mask |

**Outputs:** `paint_context` (KREA2_PAINT_CONTEXT) to [Paint](paint.md); `latent` (LATENT) to sampler; `generated_mask` (MASK) and `prepared_image` (IMAGE) for inspection; `paint_geometry` (KREA2_PAINT_GEOMETRY) to [Paint Restore](paint_restore.md); `paint_prepare_info` (STRING).

Use a regular MASK from [Mask](mask.md) or another node, not the reference attention chain. White/selected regions are regenerated. Preview the prepared image and mask before sampling. See [workflow 04](../workflows/04_outpainting_reframing.md).
