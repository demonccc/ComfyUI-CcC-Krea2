# 02 — Reference Identity Edit

[← Workflow Gallery](README.md) · [Open workflow JSON](../../workflows/02_reference_identity_edit.json)

**Status:** ☐ Awaiting image examples and ComfyUI validation  
**Category:** Edit / Reference / SAM

## Objective

Generate a new scene using a recognizable subject identity.

## How it works

A subject image and SAM masks feed Reference and Edit. The current prompt places the subject running on a sandy beach, while attempting to retain their facial identity and proportions.

## Required input photographs

- `subject.jpg` — replace this placeholder locally with a suitable licensed photograph.

## Example inputs

> Pending: upload photographs under `assets/workflows/02/`. Uncomment the Markdown below after uploading.

<!-- ![subject.jpg](../../assets/workflows/02/subject.jpg) -->

## Expected result

The same recognizable subject in a newly generated beach-running scene.

**Actual output:** Not yet documented. Do not treat the description above as a verified generation.

<!-- ![Generated result](../../assets/workflows/02/result.jpg) -->

## Workflow graph

<!-- ![ComfyUI workflow graph](../../assets/workflows/02/workflow.png) -->

## Reproduction details

| Field | Value |
|---|---|
| Workflow JSON | [`02_reference_identity_edit.json`](../../workflows/02_reference_identity_edit.json) |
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
| `result.jpg` | Generated locally from licensed input photographs | TODO | TODO | Check derivative/redistribution terms |

[← Back to gallery](README.md)
