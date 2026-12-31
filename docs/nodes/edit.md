# Krea2 CcC Edit

[Node index](README.md) · [Workflow index](../workflows/README.md) · [Source](../../ccc_krea2/modular_nodes/edit_node.py)

Builds Edit conditioning and model patch from a target latent and optional ordered references.

| Input | Meaning (default) |
| --- | --- |
| `model`, `clip`, `vae`, `latent` | Compatible model, Qwen-capable CLIP, VAE and target latent |
| `positive_prompt` | Desired result (empty) |
| `apply_krea2_edit_patch` | Install Edit runtime (true) |
| `isolate_references` (optional) | Block reference-to-other-reference attention; text, self and target remain accessible (false) |
| `references` (optional) | Chain from Reference or Prompt Creator |
| `prompt_augmentation` (optional) | Positive prompt triggers from LoRA Stack with Prompt |

The negative branch uses empty text, appearance references and neutral spatial boosts; it is not a user negative prompt. Positive conditioning uses configured Boost and regional maps. The current public node uses joint reference attention; no exposed Edit K/V cache switch. Isolation does not guarantee exact subject ownership.

**Outputs:** `patched_model` (MODEL), `positive` and `negative` (CONDITIONING), `latent` (LATENT), `edit_info` (STRING), `rope_preview` (IMAGE).

Wire the first four outputs to the sampler, decode the sampled latent with VAE Decode. RoPE preview contains four initial layout/box/image/regional Boost frames, followed by one per appearance reference. It is a diagnostic, not model conditioning. Vision-only sources are not shown. See [Reference](reference.md), [Target Latent](target_latent.md), and [spatial masking](vision_masking.md).
