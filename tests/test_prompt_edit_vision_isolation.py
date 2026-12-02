"""Regression: Prompt Creator masks must never change Edit's Vision mask route."""
import torch

from ccc_krea2.modular_nodes.reference_node import CcCKrea2Reference
from ccc_krea2.modular_nodes.mask_node import AttentionRegion, MaskChain
from ccc_krea2.modular_nodes.edit_prompt_creator_node import _collect_analysis_images
from ccc_krea2.modular_nodes.edit_node import _combine_reference_chains


def _fixture():
    original = torch.rand(1, 64, 64, 3)
    selection = torch.zeros(1, 64, 64)
    selection[:, :32, :32] = 1.0
    chain = MaskChain(
        geometry=(1, 64, 64),
        combined=selection,
        regions=(AttentionRegion(mask=selection, boost=-10.0),),
        composite_color="#ff0000",
    )
    return original, chain


def test_visual_and_vision_edit_restored_without_prompt_mask_hooks():
    source, mask = _fixture()
    chain, _ = CcCKrea2Reference().process(
        source, mask_attention=mask, vae_rope_enable=True,
        vision_enable=True, vision_resize=False,
    )
    visual, vision = chain.entries
    assert visual.image is source
    assert vision.source_image is source
    assert vision.paired_visual
    # Pre-Prompt Creator Edit path: fixed neutral composite, not colored preview.
    neutral = torch.tensor(128 / 255, dtype=source.dtype)
    torch.testing.assert_close(vision.image[:, :32, :32], torch.full_like(
        vision.image[:, :32, :32], neutral
    ))
    torch.testing.assert_close(vision.image[:, 32:, :], source[:, 32:, :])
    assert torch.all(visual.attention_weight_map[:, :32, :32] == -10)
    assert torch.all(visual.vision_visibility_map[:, :32, :32] == 0)

    images, _, _, visibility = _collect_analysis_images(chain, "full")
    assert len(images) == 1 and images[0] is source
    assert visibility == [None]
    images, _, _, visibility = _collect_analysis_images(chain, "masked")
    assert images[0] is source
    assert visibility[0] is visual.vision_visibility_map

    # Edit specs have no experimental spatial mask field; Vision already has
    # the original composite and VAE uses its own independent boost map.
    edit_chain = _combine_reference_chains(None, chain, {})
    assert len(edit_chain.specs) == 1
    spec = edit_chain.specs[0]
    assert spec.prepared_image.vision_image is vision.image
    assert not hasattr(spec, "vision_visibility_map")


def test_vision_only_edit_and_prompt_routes_remain_distinct():
    source, mask = _fixture()
    chain, _ = CcCKrea2Reference().process(
        source, mask_attention=mask, vae_rope_enable=False,
        vision_enable=True, vision_resize=False,
    )
    entry = chain.entries[0]
    assert entry.source_image is source
    assert entry.vision_visibility_map is not None
    images, _, _, masks = _collect_analysis_images(chain, "masked")
    assert images[0] is source
    assert masks[0] is entry.vision_visibility_map
    edit_chain = _combine_reference_chains(None, chain, {})
    assert not hasattr(edit_chain.specs[0], "vision_visibility_map")
    torch.testing.assert_close(
        edit_chain.specs[0].prepared_image.vision_image,
        entry.image,
    )
