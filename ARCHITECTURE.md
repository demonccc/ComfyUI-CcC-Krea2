# Architecture

## Unified Krea2 CcC Reference

Node ID: `CcCKrea2Reference`. This is the recommended reference node for new workflows.

The required inputs start with `image`, then `vae_rope_enable` and its `vae_rope_*` controls, followed by `vision_enable`, `vision_weight`, resize, mode and optional instruction. Optional inputs are `previous_references` and `mask_attention`. Disabled groups are ignored. At least one path must be enabled.

The Visual path produces an appearance/VAE entry with no automatic Qwen participation. The Vision path produces Visual or Semantic Qwen conditioning without any VAE appearance entry. Both paths can operate on the same source image, appended in Visual-then-Vision order to a shared `KREA2_REFERENCE_CHAIN`. This is compatible with Edit's existing separate spatial LoRA reference mechanism and Qwen conditioning interfaces, but Vision fidelity requires live sampling tests.

Visual and Vision classes are internal helpers of the registered unified Reference; their old standalone node IDs are not public. Migrating saved workflows is explicit.

## Public Surface

**Current code contract:** the registered node mappings in `ccc_krea2/nodes.py` are authoritative; examples in `workflows/` demonstrate supported configurations.

The package exposes these principal nodes:

~~~text
Edit:
  Krea2 CcC Visual Reference
  Krea2 CcC Vision Reference
  Krea2 CcC Size Resolver
  Krea2 CcC Latent
  Krea2 CcC Edit Prompt Creator
  Krea2 CcC Edit

Utility:
  Krea2 CcC Layout Cell
  Krea2 CcC Layout Composer

Paint:
  Krea2 CcC Paint Prepare
  Krea2 CcC Paint
  Krea2 CcC Paint Restore

LoRA / T2I:
  Krea2 CcC Lora Stack with Prompt
  Krea2 CcC Lora Stack
  Krea2 CcC Lora Stack Sliders
  Krea2 CcC Text To Image
~~~

The Reference Cache implementation was removed. There is no public Paint Geometry node. Paint geometry helpers remain internal implementation details used by Paint Prepare and Paint Restore.

## Edit Runtime (Joint or Experimental K/V)

Krea2 CcC Edit exposes a default-off `use_kv_reference` toggle. The existing joint reference attention remains the default; enabling the toggle selects the isolated t=0 K/V path derived from Paint. Both paths consume the same Qwen grounding, prepared appearance references, Boosts, attention masks and RoPE placement.

~~~text
IMAGE --> Visual Reference --> Vision Reference --> Visual Reference
             |  shared KREA2_REFERENCE_CHAIN         |
             +----------- previous_references --------+
                                                      |
                                                      v
                                                Edit.references
Latent -------------------------------> Edit.latent
Size Resolver ---------> Latent
~~~

Visual and Vision references may be interleaved. Each node appends its entry; Edit receives one ordered `references` chain and processes each type according to its own contract. Prompt Creator optionally reads only Visual entries and returns the complete chain without changes.

No alternate edit runtime is selected based on other installed custom nodes.

### Optional Prompt Creator

Edit Prompt Creator is an optional multimodal Qwen3-VL **text-generation**
layer; it does not change Edit's model conditioning or mutate its reference
chain. It accepts the ordered Reference chain, optional
`reference_edit_image`, instructions, and the same Qwen/CLIP used by Edit.

~~~text
Reference chain ----+--> Prompt Creator -- created_prompt --> Edit
                    |          |
                    |          +-- references (unchanged) --> Edit
                    +--------------------------------------> Edit
~~~

`image_analysis_mode=full` analyzes the original images without a Vision
spatial mask. `masked` uses the existing `mode="prompt"` masked Qwen path:
original pixels, masked visual patch features, masked attention keys and
merger/DeepStack masking with a conservative boundary halo. The user has
verified that Mask Boost -10 hides the corresponding image content from
Prompt Creator analysis. This path must remain untouched by fixes to Edit's
separate Vision conditioning.

Prompt Creator's preset family and `thinking` behavior are documented in
[NODES.md](NODES.md); the actual model output uses explicit `ANALYSIS:` and
`FINAL PROMPT:` sections when thinking is enabled. Full technical details:
[VISION_MASKING.md](VISION_MASKING.md).

### Image Layout

The layout utility uses a chain of independent cells and a final composer:

~~~text
IMAGE --> Layout Cell --> Layout Cell --> Layout Cell --> Layout Composer --> IMAGE
                shared KREA2_LAYOUT_CHAIN
~~~

Each cell declares a row/column or a full row/column, fit mode, alignment and signed offsets. The composer resolves Krea preset dimensions, padding and gaps before composing, rejecting overlapping or unfilled grid cells. This replaces the former sheet-specific utility.


## Visual Reference: Two Independent Representations

A Visual Reference can travel through two independent paths.

~~~text
source image
   |
   +--> Qwen path
   |      optional semantic participation
   |      optional downscale-only cap
   |      optional role-only Image N annotation
   |
   +--> appearance path
          native | crop | contain | fit
          VAE encode
          reference latent
          boost
          RoPE placement
          source reference masks / regional Boost
~~~

The Qwen copy does not need to match target pixel geometry. Appearance preparation resolves against the target geometry before VAE encoding.

The positive branch uses configured reference boosts. The grounded negative branch uses the same appearance-image vision blocks, fixed empty negative text, no role annotation text, and neutral boost 1.0.

### Reference-side attention masks

The `mask_attention` chain from `Krea2 CcC Mask` provides per-region
Boosts; in overlaps, **the last region wins**. The same mask metadata can
drive two independent behaviors:

- VAE/RoPE target-to-reference attention (appearance latent and its Boost).
- A **numeric Qwen Vision visibility map** for Prompt Creator or Reference
  → Edit. At -10, Qwen Vision visibility is 0%; at -5, 50%; at 0 or above,
  100%. This mapping is distinct from the VAE/RoPE Boost mapping.

The original source IMAGE stays unchanged. The Mask's `composite_image`
output **is** an RGB-composited image: it is intended for visualization, not
as a substitute for the Reference source when using attention-only blinding.

## Vision Reference

There are only two Reference Vision modes. Both run Qwen multimodal encoding
with the same image preparation and the same numeric Vision mask:

- **Visual** keeps Qwen's encoded image token rows, except those excluded by
  the Edit-specific spatial mask.
- **Semantic** removes **all** image rows from the Edit conditioning after
  encoding, retaining the Qwen-encoded text rows. It does not invoke Qwen
  text generation or create a synthetic description.

The unified Reference supplies the original image and
`vision_visibility_map`; its independent VAE/RoPE entry can still be enabled
or disabled. Earlier Style, Context, Reference, and internal Vision preset
values are not implicitly migrated.

### Edit Qwen Vision masking (validated gray fix)

The Edit encoder uses `spatial_vision_masks(..., mode="edit")`.
It masks excluded patch **attention keys**, without replacing RGB pixels or
zeroing patch/block/merger features. Qwen processes visual patches of 16 × 16
pixels at the processed image resolution, with one final merged image token
per **2 × 2** patch group. Mapping includes a conservative border halo.

Previously, averaged visibility allowed a token containing hidden and visible
patches to survive; zeroed visual features could also appear as neutral/gray
content. In the validated implementation, **if any of four patches is fully
hidden, that entire merged token is removed from final Edit conditioning**
in both positive and negative branches. This strict rule can discard some
visible edge content. The user confirmed that the unwanted gray output
disappeared with this fix.

**Do not modify Prompt Creator's separate, working `mode="prompt"` encoder
behavior while fixing Edit.** See [VISION_MASKING.md](VISION_MASKING.md)
for the comparison, implementation references, wiring, diagnostics and
regression guidance.

## Target Geometry

Krea pixel geometry is defined in the shared `krea_geometry.py` library: curated presets, /16 alignment, bounds, and geometry policies. Latent consumes that library while owning target content, content placement, optional target semantic metadata, and a final target image for painting aligned masks. T2I consumes the same geometry source of truth.

Dimension modes are from_image, fixed, and preset.

For image-derived and fixed dimensions:

- nearest_krea_aspect
- preserve_aspect_krea_bounds

Preset dimensions are explicit curated width/height pairs and bypass geometry policy.

When target content is enabled, content fit is independent: crop, contain, or stretch.

Visual Reference fit is a separate operation and supports native, crop, contain, and fit. RoPE placement is independent from Visual Reference pixel preparation. Visual Reference supports overlay/stacked placement, spatial/collapsed token coordinates, and latent/source geometry selection; native uses source geometry. Edit emits a `rope_preview` IMAGE built with the runtime's shared RoPE planner. Only Visual References and the target are depicted.

### Semantic Grounding Cadence

Visual Reference `semantic_grounding_px` and Latent `latent_grounding_px` use a step of 32. Vision Reference does not expose a grounding cap; its source image is passed to Qwen at tokenizer-native resolution.

## Conditioning and Runtime Transport

Appearance reference latents are attached to CONDITIONING together with reference fit, positive boost, neutral negative boost, RoPE placement, optional target region, and target attention scope.

With `use_kv_reference=false`, Edit executes the existing joint in-context sequence:

~~~text
[text | reference 1 | reference 2 | ... | target]
~~~

With `use_kv_reference=true`, each reference is encoded through independent t=0 attention to create per-layer K/V; the sampling pass contains `[text | target]` queries that can attend to cached reference keys/values. The K/V branch preserves Edit's per-reference Boost, regional masks, and RoPE coordinates through an additive target-to-reference attention bias. Reference isolation is intrinsic to K/V. This experimental path is not an identity/fidelity guarantee.

## Paint

Paint has three public phases.

~~~text
source IMAGE + MASK + VAE
        |
        v
Paint Prepare
  explicit outpaint expansion
  pad to curated Krea working geometry
  no source resize
  fill holes / grow / feather
  semantic reference
  VAE known canvas
  token-aligned noise_mask
        |
        +--> paint_context --> Paint
        +--> LATENT ---------> KSampler
        +--> paint_geometry ----------------------+
                                                   |
KSampler -> VAE Decode                            |
        |                                          |
        +------------------> Paint Restore <--------+
~~~

Paint Prepare neutralizes selected pixels in the semantic visual reference for Qwen and t=0 K/V; the sampling latent encodes the known canvas, following AnyPaint. A conservative binary token-level `noise_mask` instructs KSampler to regenerate entire affected 2x2 DiT patches rather than partially preserving source content.

Paint Prepare uses internal padding geometry helpers to choose a curated Krea working canvas that contains the requested image. If the source exceeds all supported Krea geometries, it fails with a resize instruction instead of cropping source content.

Explicit outpaint expansion belongs to the requested/final canvas. Temporary Krea padding belongs only to the working canvas and is removed by Restore.

Paint consumes KREA2_PAINT_CONTEXT. It grounds Qwen with the prepared semantic reference, attaches the pre-encoded appearance reference, and installs the Paint runtime. Its kv_cache switch is an internal runtime K/V optimization; it is not the removed public Reference Cache feature.

Paint Restore uses paint_geometry from Paint Prepare to remove temporary Krea padding. It does not expose the removed crop-only generated_mask input.

## LoRA and T2I

LoRA Stack and LoRA Stack Sliders each apply 10 MODEL-only LoRAs. LoRA Stack with Prompt applies 5 MODEL-only LoRAs and emits optional positive prompt augmentation.

Text to Image consumes optional prompt_augmentation and optional references, resolves its empty latent through the shared Krea geometry library, and returns unchanged MODEL plus conditioning and LATENT. Visual retains Qwen image rows; Semantic removes them after the same multimodal encoding. Neither mode generates analysis text. A nonempty user instruction is passed as Qwen image guidance. The explicit negative prompt remains text-only.

The checked-in `workflows/01_creative_generation.json` demonstrates the T2I runtime path, with Prompt Creator and an optional LoRA Stack upstream:

~~~text
Vision Reference ----+
                     |
UNET + CLIP ---------+
                     v
Krea2 CcC Text To Image
    +--> MODEL ---------> ModelSamplingAuraFlow -> BlackwellAttentionFix -> KSampler
    +--> positive -----------------------------------------------> KSampler
    +--> negative -----------------------------------------------> KSampler
    +--> LATENT -------------------------------------------------> KSampler
                                                                    |
                                                                    v
                                                              VAE Decode
                                                                    |
                                                                    v
                                                                SaveImage
~~~

Krea2 CcC Edit accepts `prompt_augmentation` as an optional explicit input, preserving its fixed-empty negative text contract.

## Ownership

The public architecture is implemented by the nodes registered in ccc_krea2/nodes.py. Internal helper modules may contain implementation support that is not a public ComfyUI node.

External projects that influenced individual ideas or techniques are acknowledged separately in NOTICE.

### Reference geometry ownership

Visual Reference geometry (`native`, `crop`, `contain`, `fit`) is resolved in pixel space before VAE encoding. The Edit forward consumes those prepared reference latents **without cropping or resizing them to the target**. The old `reference_fit`/`ref_fit` runtime flag and latent-space `_fit_latent` fallback have been removed. DiT patch-size padding may still be applied when required; that is not image fit/resizing. RoPE token grids are derived from the reference tensors sent to the transformer.
