# Krea2 CcC Paint Restore

[Node index](README.md) · [Workflow index](../workflows/README.md) · [Source](../../ccc_krea2/modular_nodes/paint_geometry_node.py)

Restores the decoded Paint result using the exact geometry produced by [Paint Prepare](paint_prepare.md). Removes temporary technical padding, restores requested outpaint dimensions, or places mask-guided crop edits back onto the original image.

**Required:** `image` (decoded IMAGE), `paint_geometry` (KREA2_PAINT_GEOMETRY from the same Prepare operation).

**Output:** `image` (IMAGE). Connect it to PreviewImage or SaveImage. Do not substitute an unrelated geometry payload or resize the decoded canvas before restoring.
