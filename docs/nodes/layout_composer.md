# Krea2 CcC Layout Composer

[Node index](README.md) · [Workflow index](../workflows/README.md) · [Source](../../ccc_krea2/modular_nodes/layout_node.py)

Renders a grid from the chain of [Layout Cell](layout_cell.md) entries. It fails on missing or overlapping grid cells.

**Required:** `layout` (KREA2_LAYOUT_CHAIN); `preset_size` (curated canvas, default 1024 x 1024); `padding` (0–1024, default 16); `gap` (0–1024, default 8); `background_color` (white/gray/black, default white). Available canvas presets: 1024×1024, 1536×1024, 1024×1536, 1536×1152, 1152×1536, 2048×1536, 1536×2048, 2048×1152, 1152×2048, 2048×2048.

**Outputs:** `image` (IMAGE), `layout_info` (STRING).

The composed sheet is a single normal IMAGE, not separate hidden reference slots. Connect it to [Reference](reference.md) or use it for other image processing. See [workflow 11](../workflows/11_scene_composition.md).
