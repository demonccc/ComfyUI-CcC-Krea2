# Spatial Vision masking: Prompt Creator and Reference → Edit

This document describes the **two runtime behaviors** that consume the same regional `mask_attention` data. They are intentionally different. The **Prompt Creator masking was validated by the user and must not be changed as a side effect of Edit fixes**. The final Reference → Edit `visual` masking was also confirmed to eliminate the previously observed gray output.

[Node reference](README.md) · [Reference](reference.md) · [Mask](mask.md) · [Prompt Creator](edit_prompt_creator.md) · [Edit](edit.md)

## Goals and boundaries

- Hide selected parts of a reference image from **Qwen3-VL**, without painting gray (or any other color) into the Qwen input.
- Keep the original source image intact. The mask is a separate numeric visibility map carried by Reference.
- Distinguish **Prompt Creator image analysis** from the **Qwen image tokens consumed by Edit**.
- Leave the VAE/RoPE appearance path and its regional attention behavior separate.
- Do not connect `composite_image` as the Reference's `image` when the intention is non-pixel spatial masking; it is a real, color-composited image, not the hidden attention map.

### Wiring

```text
source IMAGE -------------------------------> Krea2 CcC Reference.image
source IMAGE + mask / SAM --> Krea2 CcC Mask
                                      |
                                      +--> mask_attention --> Reference.mask_attention
                                      |
                                      +--> composite_image (visualization only;
                                           do NOT use as the original source)

Reference --> unchanged reference chain --> Prompt Creator (optional)
                                          \--> Edit
```

`Krea2 CcC Mask` supports a chain of regions. The last overlapping region wins. Its `invert` option flips each selected mask before the chain is built. The unchanged `image` output and the `mask_attention` output are not the same as `composite_image`.

## Regional Boost → Vision visibility

For **Qwen Vision**, `region_visibility_map` computes a value in `[0, 1]` for selected pixels:

```text
visibility = clamp(1 + boost / 10, 0, 1)
```

| Mask Boost | Qwen Vision visibility | Effect |
| --- | --- | --- |
| -10 | 0% | Hidden / excluded |
| -5 | 50% | Partially attenuated |
| -1 | 90% | Slightly attenuated |
| 0 | 100% | Unchanged |
| +1 to +10 | 100% | Unchanged in Qwen Vision |

The global Reference Boost (`vae_rope_boost`) supplies the initial full-image visibility, even if VAE/RoPE is disabled. Each regional mask overwrites that value; the last overlapping region wins. Outside all selected masks, visibility is determined by the global Boost (100% at the default 0). A positive Boost **does not amplify Qwen Vision**: it belongs to other attention behavior. The **VAE/RoPE Boost uses a different mapping** on the same -10…+10 scale: positive values multiply spatial attention by `1 + 0.9 × boost`, intermediate negative values use its reciprocal, and -10 blocks direct target-to-reference attention.

The numeric visibility map is reduced to Qwen's visual patch grid. ComfyUI's Qwen processor uses **16 × 16 pixel patches at the processed image resolution**, and groups **2 × 2 patches** into each final merged image token. Resizing and a conservative border halo can affect which patches are fully blocked; these are not a fixed 32 × 32 selection in the original source image.

## A. Prompt Creator: mask the *analysis*, not the reference

The Prompt Creator input `image_analysis_mode` controls only what **Qwen analyzes to generate `created_prompt`**:

- `full` (default): analyze the untouched original images, without spatial filtering.
- `masked`: analyze the untouched original images with their numerical `vision_visibility_map`. The encoder suppresses hidden visual patch features and applies masked-key attention, with a conservative border halo to prevent edge leakage.

In the implemented **Prompt Creator path** (`spatial_vision_masks(..., mode="prompt")`, the default), the Qwen vision processor:

1. Receives the original image data, not a gray or tinted composite.
2. Converts the visibility map into native Qwen patch positions.
3. Applies visibility to patch input and output features; blocks masked keys during attention and prevents hidden patch features from being reintroduced in successive vision blocks.
4. Applies regional visibility to the standard and DeepStack merger outputs.
5. Produces an analysis and a final prompt from whatever regions remain visible.

The Prompt Creator returns the **original reference chain unchanged**. Choosing `masked` does not change which references or masks later reach Edit. `full` also does not disable Reference → Edit masking. A reference with no mask remains unfiltered.

**Validated behavior:** with Mask Boost `-10`, the user confirmed Qwen's Prompt Creator analysis **does not see the excluded region**. Preserve this implementation when working on Edit.

### Prompt Creator diagnostics

The `creator_info` output includes:

```text
Image Analysis Mode: masked
Spatial Vision Masks Requested: ...
Spatial Vision Masks Applied: ...
Spatial Vision Masked Patch Counts: [...]
Spatial Vision Patch Statistics (total/blocked/partial): [...]
```

A `full` run normally reports zero requested/applied spatial masks. A report of `Spatial Vision Masks Applied` validates the encoder hook ran; output quality should be checked in the actual `thinking`/final generated text.

## B. Reference → Edit: mask the *conditioning*

`Krea2 CcC Reference` can enable `vision_enable` and `vae_rope_enable` independently. Its Vision setting offers two modes:

| Reference Vision mode | Qwen sees image during encoding? | Image token rows retained for Edit? |
| --- | --- | --- |
| `visual` | Yes, with the regional Vision mask when connected | Yes, **except** final image tokens excluded by masking |
| `semantic` | Yes, with the same regional Vision mask | No; all image-token rows are removed after encoding |

In both modes, Qwen's encoded **text rows remain**, and can carry contextual information. Neither mode uses Prompt Creator's text generation, and both are independent of VAE/RoPE latents.

### Why `visual` used to generate gray

Earlier Edit implementations suppressed hidden regions by **multiplying patch, transformer, and merger features by zero**, leaving empty/neutral visual features in the encoder. Removing only some fully hidden final rows was insufficient: **a merged token represents four patches**, and averaging their visibility let a token survive even when it included at least one fully blocked patch. This was observed as unwanted gray content in Edit when `visual` was active, while `semantic` did not exhibit it.

The current Edit-specific implementation instead:

1. Sends the **unaltered source RGB image** through Qwen patch embedding. Edit **does not** apply zeroing hooks to patch embedding, transformer block outputs, main merger, or DeepStack merger.
2. Uses a separate visibility map to restrict **attention keys**: a hidden patch (`-10`) cannot contribute as a key to other visible patches; intermediate negative Boosts reduce its attention contribution via a logarithmic weight prior.
3. Adds a conservative border halo when mapping masks to the patch grid to guard against information leaking through the Qwen resize.
4. Maps each group of **four patches** to one merged output token. The Edit keep-mask uses the **minimum**, not the mean, of those four patch visibility values: **if any patch is fully hidden, the entire merged token is excluded** from the final Edit conditioning.
5. Removes the excluded image-token rows from both positive and negative Qwen conditioning. Tokens with no fully hidden patches can remain (including partially attenuated ones). `semantic` additionally removes **all** image-token rows.

This avoids injecting blank, gray-like feature vectors into the retained `visual` conditioning. The conservative whole-token rule can lose some visible information along a mask boundary; this is deliberate to prevent hidden-source leakage.

**Validated behavior:** the user confirmed the unwanted gray output disappeared after the strict **2 × 2 merged-token exclusion** was introduced for Reference → Edit. This is a behavioral observation, not a guarantee of exact appearance preservation for every workflow or Qwen/ComfyUI version.

### Edit diagnostics

The `edit_info` output reports:

```text
Vision Mask Processing: key-attention exclusion (no zero/gray patch features)
Positive Vision Mask Blocked Patches: ...
Positive Vision Mask Partial Patches: ...
Positive Vision Mask Tokens Removed: ...
Negative Vision Mask Tokens Removed: ...
```

The number of blocked **patches** and removed final **tokens** are different because each merged token covers a 2 × 2 group. A connected Mask must be attached to the correct Reference image geometry. Visual and Semantic differ in token **retention**, not in image preparation or the input mask.

## Separation contract (do not regress)

| Aspect | Prompt Creator | Reference → Edit |
| --- | --- | --- |
| Runtime selection | `image_analysis_mode=full/masked` | `vision_enable` plus `visual/semantic` |
| Encoder mask mode | `mode="prompt"` | `mode="edit"` |
| Receives original source pixels | Yes | Yes |
| Hidden features zeroed during vision encoding | Yes, in masked mode | **No** |
| Hidden visual attention keys excluded | Yes, in masked mode | Yes |
| Border halo | Yes, in masked mode | Yes |
| 2 × 2 merged output handling | Visibility applied to merger features | **Strict min visibility; remove any token containing a fully hidden patch** |
| What is affected | Qwen analysis and `created_prompt` | Edit's retained Qwen visual conditioning |
| Reference chain changed | **No** | No change to stored reference images or VAE/RoPE latents |

**Do not “fix” the Edit gray issue by modifying Prompt Creator's already working mask path.** Conversely, Prompt Creator's `image_analysis_mode` must never silently rewrite the masks or images that Edit receives.

## Implementation pointers

- `ccc_krea2/modular_nodes/mask_node.py`: mask chain, Boost, `invert`, `composite_image`.
- `ccc_krea2/modular_nodes/reference_node.py`: transport original source pixels and `vision_visibility_map`.
- `ccc_krea2/vision_spatial_mask.py`: two scoped encoder behaviors (`mode="prompt"` / `mode="edit"`), native patch grid, key attention, merged-token visibility.
- `ccc_krea2/modular_nodes/edit_prompt_creator_node.py`: `image_analysis_mode`, analysis images, creator diagnostics and reference passthrough.
- `ccc_krea2/conditioning.py`: Edit token spans, `visual`/ `semantic` retention, exclusion of blocked merged tokens.
- `ccc_krea2/edit_engine.py`: Edit's positive/negative conditioning and `edit_info` diagnostics.
