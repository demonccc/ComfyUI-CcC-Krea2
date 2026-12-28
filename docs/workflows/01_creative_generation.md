# 01 — Creative Generation

[← Workflow Gallery](README.md) · [Open workflow JSON](../../workflows/01_creative_generation.json)

**Status:** ☐ Awaiting image examples and ComfyUI validation  
**Category:** T2I / Prompt Creator / Vision

## Objective

Text-to-image generation guided by a source inspiration photograph.

## How it works

Uses an inspiration image as a Vision-only Reference. Prompt Creator (`create_from_image_t2i`) writes an English description for Krea2 Text To Image, then the sampler generates a new image. Optional LoRA stack is disabled in the checked-in example.

## Required input photographs

- `inspiration.jpg` — replace this placeholder locally with a suitable licensed photograph.

## Example inputs

> Pending: upload photographs under `assets/workflows/01/`. Uncomment the Markdown below after uploading.

<!-- ![inspiration.jpg](../../assets/workflows/01/inspiration.jpg) -->

## Expected result

An original generated image guided by the inspiration reference (not a copy).

**Actual output:** Not yet documented. Do not treat the description above as a verified generation.

<!-- ![Generated result](../../assets/workflows/01/result.jpg) -->

## Workflow graph

<!-- ![ComfyUI workflow graph](../../assets/workflows/01/workflow.png) -->

## Reproduction details

| Field | Value |
|---|---|
| Workflow JSON | [`01_creative_generation.json`](../../workflows/01_creative_generation.json) |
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
| `inspiration.jpg` | TODO | TODO | TODO | TODO |
| `result.jpg` | Generated locally from licensed input photographs | TODO | TODO | Check derivative/redistribution terms |

[← Back to gallery](README.md)
