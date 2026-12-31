# Krea2 CcC Reference

[Node index](README.md) · [Workflow index](../workflows/README.md) · [Source](../../ccc_krea2/modular_nodes/reference_node.py)

Builds an ordered reference chain from a source IMAGE. The VAE/RoPE path controls spatial appearance; the Qwen Vision path provides multimodal conditioning. These are independent, and enabling both pairs the entries without duplicating the source in the Qwen image order. Disabling both keeps an image-only entry for Prompt Creator.

| Input or control | Meaning (default) |
| --- | --- |
| `image` | Original image |
| `vae_rope_enable` | Enable VAE/RoPE appearance (true) |
| `vae_rope_boost` | Global Boost, -10 to +10, step 0.1 (0) |
| `vae_rope_reference_fit` | `native`, `crop`, `contain`, `fit` (native) |
| `vae_rope_placement_grid` | `inside` / `outside` (inside) |
| `vae_rope_grid_horizontal_position` | center / left / right (center) |
| `vae_rope_grid_vertical_position` | center / up / down (center) |
| `vae_rope_rope_mode` | spatial / collapsed (spatial) |
| `vae_rope_reference_stack` | overlay / stacked (overlay) |
| `vae_rope_rope_geometry` | latent / source (latent) |
| `vae_rope_prompt_annotation` | Optional image role label (empty) |
| `vision_enable` | Enable Qwen guidance (true) |
| `vision_weight` | Retained Vision image-row multiplier, 0–2, step 0.05 (1) |
| `vision_resize`, `vision_max_edge` | Downscale only with bicubic resize, 384–2048, step 64 (true, 768) |
| `vision_mode` | visual / semantic (visual) |
| `previous_references` (optional) | Earlier reference chain |
| `mask_attention` (optional) | Regional chain from Mask, matching the source image geometry |

**Appearance fit:** native retains 1:1 scale and center-crops down to /16; crop selects a target-sized window without rescaling; contain scales to fit inside target bounds then crops to /16; fit covers the target and center-crops. Crop forces inside placement; native forces source RoPE geometry. Outside plus centered horizontal and vertical placement is invalid. Placement is distinct from pixel fit.

**Vision:** both modes encode the image with Qwen; visual retains eligible visual rows, semantic removes image rows after encoding but retains contextual text rows. Neither mode generates a description. Vision-only has no VAE latent. Weight scales retained rows, not contextual text, and 0 is not a guarantee of zero contextual information. There is no public Vision instruction widget.

**Boost:** spatial attention is neutral at 0, multiplied by 1 + 0.9 × boost for positive values, and divided by 1 + 0.9 × absolute boost for intermediate negatives; -10 hard-blocks direct target-to-reference attention. Qwen visibility is clamp(1 + boost/10, 0, 1), so positive Boost does not amplify Vision. The global value is the initial full-image value; regional masks override it, last overlap wins. This applies to Vision even when VAE/RoPE is off. See [spatial masking](vision_masking.md) for distinct Prompt Creator/Edit behavior.

**Outputs:** `references` (KREA2_REFERENCE_CHAIN), `reference_info` (STRING).

Chain Reference nodes via `previous_references`; connect the last chain to [Edit](edit.md), [Prompt Creator](edit_prompt_creator.md), or [T2I](text_to_image.md) for Vision-only guidance. Use original pixels, not Mask's colored preview. See [workflow 02](../workflows/02_reference_identity_edit.md).
