# 09 — Outfit & Pose Transfer

[← Workflow Gallery](README.md) · [Open workflow JSON](../../workflows/09_outfit_pose_transfer.json)

**Status:** ☐ Awaiting image examples and ComfyUI validation  
**Category:** Edit / Identity / Outfit / Pose

## Objective

Transfer subject identity into an outfit photo while retaining its pose, clothes and setting.

## How it works

Subject and outfit photographs are separate References with SAM masks. Edit asks for subject identity and body characteristics while keeping the outfit reference's apparel, pose, camera and scene.

## Required input photographs

- `subject.jpg` — replace this placeholder locally with a suitable licensed photograph.
- `outfit.jpg` — replace this placeholder locally with a suitable licensed photograph.

## Example inputs

> Pending: upload photographs under `assets/workflows/09/`. Uncomment the Markdown below after uploading.

<!-- ![subject.jpg](../../assets/workflows/09/subject.jpg) -->
<!-- ![outfit.jpg](../../assets/workflows/09/outfit.jpg) -->

## Expected result

Subject identity adapted to the outfit photo's pose, outfit and environment.

**Actual output:** Not yet documented. Do not treat the description above as a verified generation.

<!-- ![Generated result](../../assets/workflows/09/result.jpg) -->

## Workflow graph

<!-- ![ComfyUI workflow graph](../../assets/workflows/09/workflow.png) -->

## Reproduction details

| Field | Value |
|---|---|
| Workflow JSON | [`09_outfit_pose_transfer.json`](../../workflows/09_outfit_pose_transfer.json) |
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
| `subject.jpg` | TODO | TODO | TODO | TODO |
| `outfit.jpg` | TODO | TODO | TODO | TODO |
| `result.jpg` | Generated locally from licensed input photographs | TODO | TODO | Check derivative/redistribution terms |

[← Back to gallery](README.md)
