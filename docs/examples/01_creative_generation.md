# 01 — Creative Generation: Examples

[Example index](README.md) · [Workflow guide](../workflows/01_creative_generation.md) · [Project README](../../README.md) · [Workflow JSON](../../workflows/01_creative_generation.json)

These are the six original **short prompts** used to exercise the Prompt Creator in `enhance_t2i` mode. The enhancer can expand each idea into a more detailed generation prompt. The images below are locally generated example outputs, **not reference inputs**.

Images are stored in [`assets/examples/workflow_01/`](../../assets/examples/workflow_01/) and keep their original filenames. The linked outputs are already uploaded in the repository.

## Model used

All 16 example images in this gallery were generated with **Neutrino (Krea2)**. The model is available in the project author's [Hugging Face model repository](https://huggingface.co/demonccc/comfyui-models/tree/main). This identifies the model used for the gallery; the saved workflow JSON may select a different diffusion checkpoint. Select Neutrino in the diffusion model loader to reproduce this example setup.

## Comic

**Original prompt**

> A group of unlikely heroes preparing for an epic adventure, colorful comic style.

![Comic — Super_Hero_01.webp](../../assets/examples/workflow_01/Super_Hero_01.webp)

![Comic — Super_Hero_02.webp](../../assets/examples/workflow_01/Super_Hero_02.webp)

![Comic — Super_Hero_03.webp](../../assets/examples/workflow_01/Super_Hero_03.webp)

## Anime

**Original prompt**

> A young samurai walking through a bamboo forest, anime style.

![Anime — Samurai_01.webp](../../assets/examples/workflow_01/Samurai_01.webp)

![Anime — Samurai_02.webp](../../assets/examples/workflow_01/Samurai_02.webp)

![Anime — Samurai_03.webp](../../assets/examples/workflow_01/Samurai_03.webp)

## Photography

**Original prompt**

> A street musician performing in a crowded city, documentary photography.

![Photography — Street_01.webp](../../assets/examples/workflow_01/Street_01.webp)

![Photography — Street_02.webp](../../assets/examples/workflow_01/Street_02.webp)

![Photography — Street_03.webp](../../assets/examples/workflow_01/Street_03.webp)

## Sci-Fi

**Original prompt**

> An astronaut discovering an ancient alien temple on a distant planet.

![Sci-Fi — Astronaut_01.webp](../../assets/examples/workflow_01/Astronaut_01.webp)

![Sci-Fi — Astronaut_02.webp](../../assets/examples/workflow_01/Astronaut_02.webp)

## Nature

**Original prompt**

> A snow leopard resting on a rocky mountain peak.

![Nature — Leopard_01.webp](../../assets/examples/workflow_01/Leopard_01.webp)

![Nature — Leopard_02.webp](../../assets/examples/workflow_01/Leopard_02.webp)

## 3D

**Original prompt**

> A friendly dragon sleeping on a pile of golden treasures, 3D animation style.

![3D — Dragon_01.webp](../../assets/examples/workflow_01/Dragon_01.webp)

![3D — Dragon_02.webp](../../assets/examples/workflow_01/Dragon_02.webp)

![3D — Dragon_03.webp](../../assets/examples/workflow_01/Dragon_03.webp)

## Reproduction and interpretation

- The initial text above is the **user prompt**, not a saved copy of Qwen's enhanced output.
- Prompt Creator: `enhance_t2i`; results can vary because its seed behavior may randomize.
- The workflow includes optional LoRA slots, disabled by default.
- Refer to [the workflow documentation](../workflows/01_creative_generation.md) for processing and model details.
