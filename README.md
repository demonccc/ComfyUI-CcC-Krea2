# ComfyUI-CcC-Krea2

Custom nodes for Krea2 generation and editing in ComfyUI: text-to-image, reference-guided editing, Qwen Vision guidance and prompt creation, inpainting/outpainting, image layouts, and model-only LoRA stacks.

## Documentation

- **[Nodes](docs/nodes/README.md)** — all 16 registered nodes, controls, inputs, outputs and usage.
- **[Workflows](docs/workflows/README.md)** — 11 importable workflows with instructions and saved settings.
- **[Examples](docs/examples/README.md)** — generated images and example inputs, organized by workflow.
- [Architecture](docs/architecture.md) — data flow and runtime responsibilities.
- [Spatial Vision masking](docs/nodes/vision_masking.md) — regional Boost, Qwen visibility and masking behavior.

## Installation

Use a recent ComfyUI version that supports Krea2 and its Qwen-compatible text encoder. From the ComfyUI directory, with its Python environment active:

```bash
cd custom_nodes
git clone https://github.com/demonccc/ComfyUI-CcC-Krea2.git
cd ComfyUI-CcC-Krea2
python -m pip install -r requirements.txt
```

Restart ComfyUI. The registered nodes are under **Krea2 CcC Edit**. The repository's Python package requires Python 3.10 or newer.

## Models

The workflow JSONs contain example filenames, not model downloads. Select compatible weights installed locally:

| Component | ComfyUI model directory |
| --- | --- |
| Krea2 diffusion model | `models/diffusion_models/` (or configured UNET directory) |
| Krea2-compatible Qwen text encoder | `models/text_encoders/` (or configured CLIP directory) |
| Compatible VAE | `models/vae/` |
| Identity Edit / AnyPaint LoRA (for the corresponding Edit / Paint workflow) | `models/loras/` |
| Optional SAM 3.1 checkpoint, for automatic masks | `models/checkpoints/` |

The SAM path requires ComfyUI's native `SAM3_Detect` and its dedicated MODEL and CLIP. See the [Mask node](docs/nodes/mask.md) for manual masks and setup. Model compatibility and licenses should be checked before downloading weights; the project does not distribute those weights.

## Getting started

1. Open the [workflow guide](docs/workflows/README.md) and choose an example.
2. Import its JSON from the root [workflows directory](workflows/).
3. Select available diffusion, CLIP, VAE and LoRA files; replace dummy input image names as needed.
4. Inspect the prompts, reference settings or Paint masks before sampling.
5. Review the corresponding [example page](docs/examples/README.md) for supplied results or missing validation.

For a first text-only run, try [01 — Creative Generation](docs/workflows/01_creative_generation.md) and its [generated examples](docs/examples/01_creative_generation.md).

The Reference node has independent VAE/RoPE and Qwen Vision paths. Vision offers `visual` and `semantic`; Boost has separate spatial-attention and Vision-visibility effects. See [Reference](docs/nodes/reference.md) for the current contract rather than older workflow screenshots.

## Repository layout

```text
ccc_krea2/                  Python implementation
web/                       ComfyUI frontend integration
workflows/                 Importable JSON graphs
docs/
  nodes/                   Node reference and masking guide
  workflows/               Workflow usage guides
  examples/                Example galleries and reproduction notes
assets/
  examples/
    workflow_01/           Example images (other numbers as assets are added)
tests/                     Automated tests
```

## License and acknowledgements

See [LICENSE](LICENSE), [NOTICE](NOTICE) and [CHANGELOG](CHANGELOG.md). The project is informed by the ComfyUI and Krea2 community; upstream projects and attribution are recorded in NOTICE.
