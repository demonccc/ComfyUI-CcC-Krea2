# Architecture

[Project README](../README.md) · [Node reference](nodes/README.md) · [Workflows](workflows/README.md)

The [node mappings](../ccc_krea2/nodes.py) expose 16 public nodes. Standalone Visual and Vision Reference implementations are internal helpers for the public Reference node; Paint geometry is internal to Paint Prepare/Restore.

## Reference-guided Edit

```text
source image -> Mask (optional) -> Reference
                                    |
second source -> Reference <--------+ previous_references
                   |
                   +-> Prompt Creator (optional) -> references + created_prompt
                   |                                    |
                   +------------------------------------+-> Edit
target dimensions/content -> Target Latent ----------------> Edit
model (optionally with LoRA), CLIP, VAE --------------------> Edit
Edit -> model + positive/negative conditioning + latent -> sampler -> VAE Decode
```

Reference preserves ordered source images. Each source can contribute a VAE/RoPE appearance latent, Qwen Vision guidance, both, or an image-only entry for analysis. When both are enabled, the paired Vision entry represents the same source, not a second independently numbered image. Prompt Creator reads original sources once in order (except text-only enhancement modes) and forwards the chain unchanged.

Edit uses the ordered appearance references and target latent to prepare image geometry and RoPE placement. Reference latents, attention maps, boosts and positions travel through conditioning; the Edit model patch installs joint reference attention. Optional `isolate_references` blocks reference-to-other-reference attention but permits attention to text, itself and the target. The public Edit node has no reference K/V cache switch. Its negative branch uses empty text and neutral spatial boosts.

See [Reference](nodes/reference.md), [Target Latent](nodes/target_latent.md), [Edit](nodes/edit.md) and [Prompt Creator](nodes/edit_prompt_creator.md).

## Vision and spatial attention

Qwen encodes the source in both Vision modes: `visual` retains eligible image-token rows; `semantic` removes those image rows after encoding, retaining contextual text rows. Neither generates a description. Prompt Creator is the optional separate text-generation stage.

Reference and Mask use the signed -10 to +10 Boost range. Regional masks override the global Reference value in list order. The VAE/RoPE path consumes spatial attention weights; Qwen visibility uses a separate numeric map computed from the same signed Boost values. Prompt Creator and Reference-to-Edit use distinct encoder masking modes. See [spatial Vision masking](nodes/vision_masking.md) for their boundaries.

## Paint

```text
image + optional MASK + VAE -> Paint Prepare -> latent -> sampler
                                  |                      ^
                                  +-> paint_context -> Paint (model, CLIP, prompt)
                                  |                      |
                                  +-> paint_geometry     +-> model + conditioning
                                         |
sampler -> VAE Decode -> Paint Restore <-+
```

Paint Prepare builds native-resolution padding or mask-guided crop/outpaint geometry, semantic reference, pre-encoded appearance reference and noise mask. Paint creates conditioning and optionally installs the registered t=0 K/V runtime. Restore removes technical padding and restores the requested canvas. See [Paint Prepare](nodes/paint_prepare.md), [Paint](nodes/paint.md) and [Paint Restore](nodes/paint_restore.md).

## T2I, layouts and LoRA

Text To Image creates an empty latent and native conditioning. Optional Vision entries contribute multimodal positive conditioning without invoking Edit's spatial reference runtime. A Layout Cell chain and Layout Composer produce a normal IMAGE that can be used as a single reference. LoRA stacks apply model-only weights; the with-Prompt variant additionally provides explicit positive-prompt augmentation to Edit, Paint or T2I.

See [Text To Image](nodes/text_to_image.md), [Layout Composer](nodes/layout_composer.md) and [LoRA Stack with Prompt](nodes/lora_stack_with_prompt.md).

## Implementation map

| Responsibility | Source |
| --- | --- |
| Public registration | [nodes.py](../ccc_krea2/nodes.py) |
| Reference chain and spatial visibility | [reference_node.py](../ccc_krea2/modular_nodes/reference_node.py), [vision_spatial_mask.py](../ccc_krea2/vision_spatial_mask.py) |
| Edit orchestration, conditioning, model patch | [edit_node.py](../ccc_krea2/modular_nodes/edit_node.py), [edit_engine.py](../ccc_krea2/edit_engine.py), [conditioning.py](../ccc_krea2/conditioning.py), [patch.py](../ccc_krea2/patch.py) |
| Target and reference geometry | [krea_geometry.py](../ccc_krea2/krea_geometry.py), [krea2edit_geometry.py](../ccc_krea2/krea2edit_geometry.py), [rope_position.py](../ccc_krea2/modular_nodes/rope_position.py) |
| Paint preparation, geometry and runtime | [paint_prepare_node.py](../ccc_krea2/modular_nodes/paint_prepare_node.py), [paint_geometry_node.py](../ccc_krea2/modular_nodes/paint_geometry_node.py), [paint_patch.py](../ccc_krea2/paint_patch.py) |
