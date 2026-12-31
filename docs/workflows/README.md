# Workflows

[Project README](../../README.md) · [Nodes](../nodes/README.md) · [Example galleries](../examples/README.md)

Import a JSON from [workflows/](../../workflows/), then follow its guide. Model filenames and input placeholders must be replaced with available local files. The descriptions and settings below reflect the committed graphs, not a claim that all have been run on a GPU.

| Workflow | Guide | JSON | Examples |
| --- | --- | --- | --- |
| 01 — Creative Generation | [Guide](01_creative_generation.md) | [JSON](../../workflows/01_creative_generation.json) | [Examples](../examples/01_creative_generation.md) |
| 02 — Reference Identity Edit | [Guide](02_reference_identity_edit.md) | [JSON](../../workflows/02_reference_identity_edit.json) | [Examples](../examples/02_reference_identity_edit.md) |
| 03 — Inpaint Remove Object — background and appearance replacement | [Guide](03_inpaint_remove_object.md) | [JSON](../../workflows/03_inpaint_remove_object.json) | [Examples](../examples/03_inpaint_remove_object.md) |
| 04 — Outpainting & Reframing | [Guide](04_outpainting_reframing.md) | [JSON](../../workflows/04_outpainting_reframing.json) | [Examples](../examples/04_outpainting_reframing.md) |
| 05 — Inpainting Edit | [Guide](05_inpainting_edit.md) | [JSON](../../workflows/05_inpainting_edit.json) | [Examples](../examples/05_inpainting_edit.md) |
| 06 — Inpaint Outfit Transfer | [Guide](06_inpaint_outfit_transfer.md) | [JSON](../../workflows/06_inpaint_outfit_transfer.json) | [Examples](../examples/06_inpaint_outfit_transfer.md) |
| 07 — Edit Outfit Transfer | [Guide](07_edit_outfit_transfer.md) | [JSON](../../workflows/07_edit_outfit_transfer.json) | [Examples](../examples/07_edit_outfit_transfer.md) |
| 08 — Identity & Scene Transfer | [Guide](08_identity_scene_transfer.md) | [JSON](../../workflows/08_identity_scene_transfer.json) | [Examples](../examples/08_identity_scene_transfer.md) |
| 09 — Outfit & Pose Transfer | [Guide](09_outfit_pose_transfer.md) | [JSON](../../workflows/09_outfit_pose_transfer.json) | [Examples](../examples/09_outfit_pose_transfer.md) |
| 10 — Character Consistency | [Guide](10_character_consistency.md) | [JSON](../../workflows/10_character_consistency.json) | [Examples](../examples/10_character_consistency.md) |
| 11 — Scene Composition | [Guide](11_scene_composition.md) | [JSON](../../workflows/11_scene_composition.json) | [Examples](../examples/11_scene_composition.md) |

## Important distinctions

- Workflows 03–06 use Paint with regeneration masks; Reference Boost in an Edit workflow is not a Paint mask.
- 03 keeps its existing filename but the saved graph targets background and appearance replacement.
- 07 keeps the subject composition, while 09 targets the outfit photo composition.
- 10 and 11 use Prompt Creator; inspect the effective generated prompt before evaluating output.
- 05 and 06 retain legacy Restore links in their checked-in JSON; see their compatibility notes.
