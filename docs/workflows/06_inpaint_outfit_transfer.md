# 06 — Inpaint Outfit Transfer

[← Workflow Gallery](README.md) · [Open workflow JSON](../../workflows/06_inpaint_outfit_transfer.json)

**Status:** ☐ Awaiting image examples and ComfyUI validation  
**Category:** Inpainting / Outfit / Paint

## Objective

Replace clothing in a source photo using a second outfit photograph.

## How it works

SAM isolates clothing on the source image. Paint uses the outfit image as an additional visual reference and regenerates only the masked clothing, then restores the original canvas.

## Required input photographs

- `source.jpg` — replace this placeholder locally with a suitable licensed photograph.
- `outfit.jpg` — replace this placeholder locally with a suitable licensed photograph.

## Example inputs

> Pending: upload photographs under `assets/workflows/06/`. Uncomment the Markdown below after uploading.

<!-- ![source.jpg](../../assets/workflows/06/source.jpg) -->
<!-- ![outfit.jpg](../../assets/workflows/06/outfit.jpg) -->

## Expected result

The source person wearing the reference outfit, with pose and surroundings preserved.

**Actual output:** Not yet documented. Do not treat the description above as a verified generation.

<!-- ![Generated result](../../assets/workflows/06/result.jpg) -->

## Workflow graph

<!-- ![ComfyUI workflow graph](../../assets/workflows/06/workflow.png) -->

## Reproduction details

| Field | Value |
|---|---|
| Workflow JSON | [`06_inpaint_outfit_transfer.json`](../../workflows/06_inpaint_outfit_transfer.json) |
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
| `outfit.jpg` | TODO | TODO | TODO | TODO |
| `result.jpg` | Generated locally from licensed input photographs | TODO | TODO | Check derivative/redistribution terms |

[← Back to gallery](README.md)
