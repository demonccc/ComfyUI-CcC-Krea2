# 03 — Inpaint Remove Object (current JSON: background replacement)

[← Workflow Gallery](README.md) · [Open workflow JSON](../../workflows/03_inpaint_remove_object.json)

**Status:** ☐ Awaiting image examples and ComfyUI validation  
**Category:** Paint / SAM / background replacement

## Objective

Preserve the person while regenerating the surroundings.

## How it works

Despite the filename, the current graph uses chained SAM masks and Paint Prepare / Paint / Restore to preserve the subject while regenerating a fantasy forest/background. Confirm the intended scope before renaming.

## Required input photographs

- `subject.jpg` — replace this placeholder locally with a suitable licensed photograph.

## Example inputs

> Pending: upload photographs under `assets/workflows/03/`. Uncomment the Markdown below after uploading.

<!-- ![subject.jpg](../../assets/workflows/03/subject.jpg) -->

## Expected result

Subject preserved while surrounding scenery is replaced.

**Actual output:** Not yet documented. Do not treat the description above as a verified generation.

<!-- ![Generated result](../../assets/workflows/03/result.jpg) -->

## Workflow graph

<!-- ![ComfyUI workflow graph](../../assets/workflows/03/workflow.png) -->

## Reproduction details

| Field | Value |
|---|---|
| Workflow JSON | [`03_inpaint_remove_object.json`](../../workflows/03_inpaint_remove_object.json) |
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
