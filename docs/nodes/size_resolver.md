# Krea2 CcC Size Resolver

[Node index](README.md) · [Workflow index](../workflows/README.md) · [Source](../../ccc_krea2/modular_nodes/size_resolver_node.py)

Resolves dimensions from two sources without modifying either IMAGE.

**Required:** `long_edge_image` supplies only its longest edge, and `aspect_ratio_image` supplies width-to-height proportions.

**Outputs:** `width` (INT), `height` (INT).

Connect the outputs to [Target Latent](target_latent.md) in fixed mode (convert width/height widgets to inputs if needed). Target Latent owns Krea2 bounds and /16 alignment; verify the resolved values are in its supported range.
