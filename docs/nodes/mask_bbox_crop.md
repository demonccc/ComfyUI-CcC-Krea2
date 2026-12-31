# Krea2 CcC Mask BBox Crop

[Node index](README.md) · [Workflow index](../workflows/README.md) · [Source](../../ccc_krea2/modular_nodes/mask_bbox_crop_node.py)

Crops IMAGE and MASK to the nonzero mask bounding box without resizing. Empty masks select the entire image.

**Required:** `image` (IMAGE), `mask` (MASK), and `grow_left`, `grow_right`, `grow_up`, `grow_down` (integer margins, 0–8192, default 0, step 1). Margins are clamped to image borders.

**Outputs:** `cropped_image` (IMAGE), `cropped_mask` (MASK), `bbox_mask` (full-size rectangular MASK), `x`, `y`, `width`, `height` (INT).

Use the cropped image and cropped mask together when building a [Reference](reference.md) or a [Paint Prepare](paint_prepare.md) canvas. The full-size bbox_mask is useful for inspecting the expanded crop; it is not the cropped mask.
