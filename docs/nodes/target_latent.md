# Krea2 CcC Target Latent

[Node index](README.md) · [Workflow index](../workflows/README.md) · [Source](../../ccc_krea2/modular_nodes/latent_node.py)

Produces the target LATENT for Edit and an aligned IMAGE for inspection.

| Input or control | Meaning (default) |
| --- | --- |
| `vae` | Compatible VAE |
| `dimensions` | preset / fixed / from_image (preset) |
| `width`, `height` | 1024–2048, step 16 (1024) |
| `aspect_ratio` | 1:1, 4:3, 3:4, 3:2, 2:3, 16:9, 9:16 (1:1) |
| `megapixels` | 1–4, step 0.01 (1) |
| `content` | empty / from_image (empty) |
| `content_fit` | crop / contain / stretch (crop) |
| `latent_vision_enable` | Qwen target-content context (false) |
| `latent_vision_resize`, `latent_vision_max_edge` | true, 768 (384–2048, step 64) |
| `latent_vision_annotation` | Optional target role label (empty) |
| `latent_vision_mode` | visual / semantic (visual) |
| `batch_size` | 1–64 (1) |
| `dimensions_image`, `content_image` (optional) | Required for matching from_image modes |

Preset MP uses 1024² pixels per unit and clamps to feasible bounds for the requested aspect; fixed dimensions validate bounds and align to /16; from_image proportionally downsizes if needed, aligns and clamps each side to 1024–2048 (extreme aspects can change). No public geometry_policy widget. The dimensions source and actual image content are independent; empty content has no target Vision. Target Vision applies only to from_image content, independently of other reference nodes.

**Outputs:** `latent` (LATENT), `latent_info` (STRING), `target_image` (IMAGE aligned to the resolved pixel grid). Connect latent to [Edit](edit.md).
