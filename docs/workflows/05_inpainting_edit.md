# 05 — Inpainting Edit

[← Workflow Gallery](README.md) · [Open workflow JSON](../../workflows/05_inpainting_edit.json)

**Status:** ☐ Awaiting image examples and ComfyUI validation  
**Category:** Inpainting / SAM / Paint

## Objective

Regenerate a specific selected region without changing the rest of the source.

## How it works

SAM selects an area (the checked-in prompt targets a woman on the right); Paint Prepare produces the inpainting canvas, Paint fills the region and Restore returns the native image dimensions.

## Required input photographs

- `source.jpg` — replace this placeholder locally with a suitable licensed photograph.

## Example inputs

> Pending: upload photographs under `assets/workflows/05/`. Uncomment the Markdown below after uploading.

<!-- ![source.jpg](../../assets/workflows/05/source.jpg) -->

## Expected result

Selected object/person removed or reconstructed with plausible surroundings.

**Actual output:** Not yet documented. Do not treat the description above as a verified generation.

<!-- ![Generated result](../../assets/workflows/05/result.jpg) -->

## Workflow graph

<!-- ![ComfyUI workflow graph](../../assets/workflows/05/workflow.png) -->

## Reproduction details

| Field | Value |
|---|---|
| Workflow JSON | [`05_inpainting_edit.json`](../../workflows/05_inpainting_edit.json) |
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
| `source.jpg` | TODO | TODO | TODO | TODO |
| `result.jpg` | Generated locally from licensed input photographs | TODO | TODO | Check derivative/redistribution terms |

[← Back to gallery](README.md)
