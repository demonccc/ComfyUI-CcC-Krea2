# 10 — Character Consistency

[← Workflow Gallery](README.md) · [Open workflow JSON](../../workflows/10_character_consistency.json)

**Status:** ☐ Awaiting image examples and ComfyUI validation  
**Category:** Edit / Prompt Creator / Identity

## Objective

Keep a canonical subject identity consistent across a different action or environment.

## How it works

A scene/pose photo and a subject photo feed References and Prompt Creator (`create_from_image_i2i`). Prompt Creator builds the Edit prompt; SAM regions emphasize body and face/hair fidelity.

## Required input photographs

- `scene.jpg` — replace this placeholder locally with a suitable licensed photograph.
- `subject.jpg` — replace this placeholder locally with a suitable licensed photograph.

## Example inputs

> Pending: upload photographs under `assets/workflows/10/`. Uncomment the Markdown below after uploading.

<!-- ![scene.jpg](../../assets/workflows/10/scene.jpg) -->
<!-- ![subject.jpg](../../assets/workflows/10/subject.jpg) -->

## Expected result

The same recognizable character in the referenced new pose/scene.

**Actual output:** Not yet documented. Do not treat the description above as a verified generation.

<!-- ![Generated result](../../assets/workflows/10/result.jpg) -->

## Workflow graph

<!-- ![ComfyUI workflow graph](../../assets/workflows/10/workflow.png) -->

## Reproduction details

| Field | Value |
|---|---|
| Workflow JSON | [`10_character_consistency.json`](../../workflows/10_character_consistency.json) |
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
