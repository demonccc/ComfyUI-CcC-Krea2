# 08 — Identity & Scene Transfer

[← Workflow Gallery](README.md) · [Open workflow JSON](../../workflows/08_identity_scene_transfer.json)

**Status:** ☐ Awaiting image examples and ComfyUI validation  
**Category:** Edit / Identity / Pose / SAM

## Objective

Replace the person in a scene with a subject identity while retaining the scene's pose and composition.

## How it works

Scene and subject images flow through separate Reference nodes with SAM masks. Edit aims to preserve the subject identity and body characteristics while reproducing the person-in-scene pose and keeping the environment unchanged.

## Required input photographs

- `scene.jpg` — replace this placeholder locally with a suitable licensed photograph.
- `subject.jpg` — replace this placeholder locally with a suitable licensed photograph.

## Example inputs

> Pending: upload photographs under `assets/workflows/08/`. Uncomment the Markdown below after uploading.

<!-- ![scene.jpg](../../assets/workflows/08/scene.jpg) -->
<!-- ![subject.jpg](../../assets/workflows/08/subject.jpg) -->

## Expected result

One person matching the subject identity, positioned like the original scene person.

**Actual output:** Not yet documented. Do not treat the description above as a verified generation.

<!-- ![Generated result](../../assets/workflows/08/result.jpg) -->

## Workflow graph

<!-- ![ComfyUI workflow graph](../../assets/workflows/08/workflow.png) -->

## Reproduction details

| Field | Value |
|---|---|
| Workflow JSON | [`08_identity_scene_transfer.json`](../../workflows/08_identity_scene_transfer.json) |
| Model / version | TODO |
| Edit LoRA / additional LoRAs | TODO |
| ComfyUI / custom node revision | TODO |
| Seed / sampler / steps / CFG | TODO |
| Important Reference / Vision / mask boosts | TODO |
| Effective prompt (if generated) | TODO |
| Result reviewed | ☐ No |

## Observations and limitations

- TODO: Note what changed, what remained stable and whether the intended behavior was achieved.
- TODO: Document failure cases and any adjustments used for the published result.

## Image credits and license

| Image | Source URL | Author | License | Notes |
|---|---|---|---|---|
| `scene.jpg` | TODO | TODO | TODO | TODO |
| `subject.jpg` | TODO | TODO | TODO | TODO |
| `result.jpg` | Generated locally from licensed input photographs | TODO | TODO | Check derivative/redistribution terms |

[← Back to gallery](README.md)
