# Krea2 CcC Layout Cell

[Node index](README.md) · [Workflow index](../workflows/README.md) · [Source](../../ccc_krea2/modular_nodes/layout_node.py)

Adds an IMAGE to an ordered layout chain.

| Input or control | Meaning (default) |
| --- | --- |
| `image` | Source IMAGE |
| `placement` | cell / full_row / full_column (cell) |
| `row`, `column` | 1–100 (1) |
| `fit` | contain / stretch / crop / fit (contain) |
| `resize_percent` | 1–1000%, step 1 (100; crop only) |
| `horizontal_position`, `vertical_position` | left/center/right, up/center/down (center; crop/fit) |
| `offset_x`, `offset_y` | -16384 to 16384 (0; crop/fit) |
| `previous_layout` (optional) | Prior chain |

**Output:** `layout` (KREA2_LAYOUT_CHAIN). Chain cells, then pass the final chain to [Layout Composer](layout_composer.md). For fit, cover the cell proportionally and crop overflow; crop uses the explicit resize percentage; contain centers proportionally, stretch fills exactly.
