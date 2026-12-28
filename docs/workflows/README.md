# Workflow Gallery

This is the index for the example workflows shipped in [`workflows/`](../../workflows/). Each workflow has its own page with a purpose, source-image slots and a results section that can be filled in later.

**Status:** documentation in progress. Workflow 01 has a supplied set of example generations; other workflows still require review and examples. Test each workflow in ComfyUI and document any limitations.

| # | Example | Purpose | Status |
|---|---|---|---|
| 01 | [Creative Generation](01_creative_generation.md) ([examples](01_creative_generation_examples.md)) | Text-to-image generation from short prompts, optionally expanded by Qwen; no reference image. | ✓ Examples supplied |
| 02 | [Reference Identity Edit](02_reference_identity_edit.md) | Generate a new scene using a recognizable subject identity. | ☐ Pending example |
| 03 | [Inpaint Remove Object (current JSON: background replacement)](03_inpaint_remove_object.md) | Preserve the person while regenerating the surroundings. | ☐ Pending example |
| 04 | [Outpainting & Reframing](04_outpainting_reframing.md) | Extend a photograph beyond its original image borders. | ☐ Pending example |
| 05 | [Inpainting Edit](05_inpainting_edit.md) | Regenerate a specific selected region without changing the rest of the source. | ☐ Pending example |
| 06 | [Inpaint Outfit Transfer](06_inpaint_outfit_transfer.md) | Replace clothing in a source photo using a second outfit photograph. | ☐ Pending example |
| 07 | [Edit Outfit Transfer](07_edit_outfit_transfer.md) | Transfer a full outfit to a subject while preserving their original pose and environment. | ☐ Pending example |
| 08 | [Identity & Scene Transfer](08_identity_scene_transfer.md) | Replace the person in a scene with a subject identity while retaining the scene's pose and composition. | ☐ Pending example |
| 09 | [Outfit & Pose Transfer](09_outfit_pose_transfer.md) | Transfer subject identity into an outfit photo while retaining its pose, clothes and setting. | ☐ Pending example |
| 10 | [Character Consistency](10_character_consistency.md) | Keep a canonical subject identity consistent across a different action or environment. | ☐ Pending example |
| 11 | [Scene Composition](11_scene_composition.md) | Combine multiple visual sources into one coherent photographic scene. | ☐ Pending example |

## Add images and results

For each workflow create `assets/workflows/NN/` with the corresponding files. Use the filenames listed on its documentation page. Add the generated output as `result.jpg` and, optionally, `workflow.png` (graph screenshot). Each page has commented-out image Markdown to enable once the files are uploaded.

Document the **source URL, photographer/author, exact license, attribution and download date** in `assets/workflows/NN/LICENSES.md` or the credits table on the workflow page. CC0/public domain and compatible Creative Commons licensing are preferred; check whether the source permits redistribution, adaptations and identifiable-person usage.

**Privacy:** do not commit workspace-specific filenames, paths, personal photos or ComfyUI input metadata into example JSON. Checked-in `LoadImage` fields must remain generic dummy names, such as `subject.jpg`, `scene.jpg`, `source.jpg`, `outfit.jpg` or `inspiration.jpg`. Users can load their own inputs locally.

## Review checklist

- [ ] Confirm intended behavior and current node configuration.
- [ ] Choose reusable, license-verified real photographs.
- [ ] Add inputs and record individual source credits.
- [ ] Execute a reproducible generation with model/LoRA versions, seed and relevant settings.
- [ ] Upload result and optionally a screenshot of the ComfyUI graph.
- [ ] Describe observed behavior and known limitations; mark the page verified.
- [ ] Recheck that the workflow JSON contains dummy filenames only.

### Notes

- **03** is currently named `inpaint_remove_object`, but its graph and prompt are configured for background replacement around a preserved subject. Decide whether to rename or reconfigure it during review.
- **06** uses masked Paint inpainting for outfit transfer; **07** uses Edit with subject/outfit references to preserve the subject's pose and scene; **09** starts from the outfit reference's pose/scene while transferring subject identity.
- **10** and **11** generate their edit prompts through Prompt Creator; document the effective prompt alongside each result when validating.
