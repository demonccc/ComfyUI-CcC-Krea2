# 07 — Edit Outfit Transfer

[← Workflow Gallery](README.md) · [Open workflow JSON](../../workflows/07_edit_outfit_transfer.json)

**Status:** ☐ Awaiting image examples and ComfyUI validation  
**Category:** Edit / Outfit / VAE-RoPE / Vision

## Objective

Transfer a full outfit to a subject while preserving their original pose and environment.

## How it works

Two Reference inputs supply subject and outfit; regional SAM masks adjust identity and clothing influence. Edit requests clothing, footwear and accessories from the outfit image without changing the subject's pose or background.

## Required input photographs

- `subject.jpg` — replace this placeholder locally with a suitable licensed photograph.
- `outfit.jpg` — replace this placeholder locally with a suitable licensed photograph.

## Example inputs

> Pending: upload photographs under `assets/workflows/07/`. Uncomment the Markdown below after uploading.

<!-- ![subject.jpg](../../assets/workflows/07/subject.jpg) -->
<!-- ![outfit.jpg](../../assets/workflows/07/outfit.jpg) -->

## Expected result

Original subject and pose with the new outfit applied.

**Actual output:** Not yet documented. Do not treat the description above as a verified generation.

<!-- ![Generated result](../../assets/workflows/07/result.jpg) -->

## Workflow graph

<!-- ![ComfyUI workflow graph](../../assets/workflows/07/workflow.png) -->

## Reproduction details

| Field | Value |
|---|---|
| Workflow JSON | [`07_edit_outfit_transfer.json`](../../workflows/07_edit_outfit_transfer.json) |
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
