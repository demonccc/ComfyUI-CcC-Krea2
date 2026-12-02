"""Behavioral tests for global boosts and regional attention masks."""

import math

import pytest
import torch

from ccc_krea2.patch import _compute_ref_attention_bias_patchified


def bias_for(*, boosts, grids=None,
             target_grid=(2, 4), batch_size=1):
    grids = grids or [(2, 2)] * len(boosts)
    return _compute_ref_attention_bias_patchified(
        boosts=boosts,
        txt_len=3,
        ref_token_lens=[h * w for h, w in grids],
        tgt_len=target_grid[0] * target_grid[1],
        ref_token_grids=grids,
        device=torch.device("cpu"),
        dtype=torch.float32,
        batch_size=batch_size,
    )


def test_unmasked_reference_boost_is_global_and_neutral_is_noop():
    assert bias_for(boosts=[0.0]) is None
    bias = bias_for(boosts=[2.0])
    # Three text tokens, four reference tokens, eight target tokens.
    torch.testing.assert_close(
        bias[0, 0, 7:, 3:7], torch.full((8, 4), math.log(2.8))
    )


def test_boost_inputs_are_signed_and_increment_by_tenth():
    from ccc_krea2.modular_nodes.visual_reference_node import CcCKrea2VisualReference
    from ccc_krea2.modular_nodes.mask_node import CcCKrea2Mask

    for spec in (
        CcCKrea2VisualReference.INPUT_TYPES()["required"]["boost"],
        CcCKrea2Mask.INPUT_TYPES()["required"]["boost"],
    ):
        assert spec[1]["default"] == 0.0
        assert spec[1]["min"] == -10.0
        assert spec[1]["max"] == 10.0
        assert spec[1]["step"] == 0.1

    assert CcCKrea2Mask.INPUT_TYPES()["required"]["boost"][1]["display"] == "slider"
    assert "display" not in CcCKrea2Mask.INPUT_TYPES()["required"]["confidence"][1]

    bias = bias_for(boosts=[0.1])
    torch.testing.assert_close(
        bias[0, 0, 7:, 3:7],
        torch.full((8, 4), math.log(1.09)),
    )


def test_signed_boost_preserves_previous_multiplier_range():
    # Check the agreed symmetric exponential mapping at every integer step.
    for value in range(-9, 11):
        expected = 1 + 0.9 * value if value >= 0 else 1 / (1 + 0.9 * abs(value))
        bias = bias_for(boosts=[value])
        if value == 0:
            assert bias is None
        else:
            torch.testing.assert_close(
                bias[0, 0, 7:, 3:7],
                torch.full((8, 4), math.log(expected)),
            )


def test_minus_ten_boost_blocks_direct_reference_attention():
    bias = bias_for(boosts=[-10.0])
    assert torch.isneginf(bias[0, 0, 7:, 3:7]).all()
    assert (bias[0, 0, :7, :] == 0).all()
    assert (bias[0, 0, 7:, :3] == 0).all()
    assert (bias[0, 0, 7:, 7:] == 0).all()


def test_minus_ten_blocks_only_its_reference():
    bias = bias_for(boosts=[-10.0, 2.0])
    assert torch.isneginf(bias[0, 0, 11:, 3:7]).all()
    torch.testing.assert_close(
        bias[0, 0, 11:, 7:11],
        torch.full((8, 4), math.log(2.8)),
    )


def test_regional_minus_ten_blocks_while_zero_remains_neutral():
    weight_map = torch.tensor([[[-10., 2.], [0., -10.]]])
    bias = _compute_ref_attention_bias_patchified(
        boosts=[0.0], txt_len=3, ref_token_lens=[4], tgt_len=8,
        ref_token_grids=[(2, 2)], ref_attention_maps=[weight_map],
        device=torch.device("cpu"), dtype=torch.float32,
    )
    selected = bias[0, 0, 7:, 3:7]
    assert torch.isneginf(selected[:, [0, 3]]).all()
    torch.testing.assert_close(selected[:, 1], torch.full((8,), math.log(2.8)))
    assert (selected[:, 2] == 0).all()


@pytest.mark.parametrize("boost", [-10.0, -9.9, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 0.1, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0])
def test_uniform_regional_boost_matches_global(boost):
    regional = _compute_ref_attention_bias_patchified(
        boosts=[0.0], txt_len=3, ref_token_lens=[4], tgt_len=8,
        ref_token_grids=[(2, 2)],
        ref_attention_maps=[torch.full((1, 2, 2), boost)],
        device=torch.device("cpu"), dtype=torch.float32,
    )
    global_bias = bias_for(boosts=[boost])
    if global_bias is None:
        assert (regional == 0).all()
    else:
        torch.testing.assert_close(regional, global_bias)


def test_negative_boost_reduces_attention():
    bias = bias_for(boosts=[-2.0])
    torch.testing.assert_close(bias[0, 0, 7:, 3:7], torch.full((8, 4), math.log(1.0 / 2.8)))


def test_out_of_range_boost_is_rejected():
    with pytest.raises(ValueError, match=r"\[-10, 10\]"):
        bias_for(boosts=[-10.1])


def test_mask_composite_effective_boost_last_region_wins():
    from ccc_krea2.modular_nodes.mask_node import CcCKrea2Mask
    source = torch.ones((1, 4, 4, 3))
    full = torch.ones((1, 4, 4))
    left = torch.zeros((1, 4, 4))
    left[:, :, :2] = 1.0
    center = torch.zeros((1, 4, 4))
    center[:, 1:3, 1:3] = 1.0
    node = CcCKrea2Mask()
    _, _, first, _, _ = node.process(source, source="mask", mask=full, boost=-3.0)
    _, _, second, _, _ = node.process(
        source, source="mask", mask=left, boost=10.0,
        previous_mask_attention=first,
    )
    original, union, third, composite, _ = node.process(
        source, source="mask", mask=center, boost=-10.0,
        previous_mask_attention=second, composite_color="#000000",
    )
    torch.testing.assert_close(original, source)
    assert torch.all(union == 1)
    assert len(third.regions) == 3
    # The last region overrides even Boost +10; outside it is Boost -3 or +10.
    assert composite[0, 1, 1, 0].item() == pytest.approx(0.0)
    assert composite[0, 0, 0, 0].item() == pytest.approx(0.7)
    assert composite[0, 0, 3, 0].item() == pytest.approx(1.0)


def test_mask_composite_color_and_unselected_pixels():
    from ccc_krea2.modular_nodes.mask_node import CcCKrea2Mask
    source = torch.ones((1, 2, 2, 3))
    selection = torch.zeros((1, 2, 2))
    selection[0, 0, 0] = 1.0
    _, _, _, composite, _ = CcCKrea2Mask().process(
        source, source="mask", mask=selection, boost=10,
        composite_color="#FF0000",
    )
    # Positive Boost preserves the pixels; unselected pixels also stay intact.
    torch.testing.assert_close(composite[0, 0, 0], torch.ones(3))
    torch.testing.assert_close(composite[0, 1, 1], torch.ones(3))


def test_mask_composite_rejects_invalid_hex():
    from ccc_krea2.modular_nodes.mask_node import CcCKrea2Mask
    with pytest.raises(ValueError, match="composite_color"):
        CcCKrea2Mask().process(
            torch.ones((1, 2, 2, 3)), source="mask",
            mask=torch.ones((1, 2, 2)), composite_color="red",
        )


def test_composite_unselected_pixels_remain_exact_for_minus_ten_boost():
    from ccc_krea2.modular_nodes.mask_node import CcCKrea2Mask
    source = torch.tensor([[[[0.2, 0.3, 0.4], [0.7, 0.6, 0.5]]]])
    selection = torch.tensor([[[1.0, 0.0]]])
    original, _, _, composite, _ = CcCKrea2Mask().process(
        source, source="mask", mask=selection, boost=-10,
        composite_color="#000000",
    )
    torch.testing.assert_close(composite[0, 0, 1], original[0, 0, 1])
    torch.testing.assert_close(composite[0, 0, 0], torch.zeros_like(source[0, 0, 0]))


def test_unified_reference_boost_regions_override_global_only_inside_masks():
    from ccc_krea2.modular_nodes.reference_node import CcCKrea2Reference
    from ccc_krea2.modular_nodes.mask_node import CcCKrea2Mask

    image = torch.ones((1, 4, 4, 3))
    selected = torch.zeros((1, 4, 4))
    selected[:, 1:3, 1:3] = 1
    mask_chain = CcCKrea2Mask().process(
        image, source="mask", mask=selected, boost=-10,
    )[2]
    node = CcCKrea2Reference()
    assert "mask_attention" in node.INPUT_TYPES()["optional"]
    assert "reference_boost_mask" not in node.INPUT_TYPES()["optional"]
    refs, _ = node.process(
        image=image, vae_rope_enable=True, vision_enable=False,
        vae_rope_boost=2.0, mask_attention=mask_chain,
    )
    entry = refs.entries[0]
    assert entry.boost == pytest.approx(2.0)
    assert entry.attention_weight_map[0, 0, 0].item() == pytest.approx(2.0)
    assert entry.attention_weight_map[0, 1, 1].item() == pytest.approx(-10.0


def test_unified_reference_regional_masks_last_wins():
    from ccc_krea2.modular_nodes.reference_node import CcCKrea2Reference
    from ccc_krea2.modular_nodes.mask_node import CcCKrea2Mask

    image = torch.ones((1, 4, 4, 3))
    left = torch.zeros((1, 4, 4))
    left[:, :, :2] = 1
    center = torch.zeros((1, 4, 4))
    center[:, 1:3, 1:3] = 1
    mask_node = CcCKrea2Mask()
    earlier = mask_node.process(image, source="mask", mask=left, boost=4)[2]
    latest = mask_node.process(
        image, source="mask", mask=center, boost=-2,
        previous_mask_attention=earlier,
    )[2]
    refs, _ = CcCKrea2Reference().process(
        image=image, vae_rope_enable=True, vision_enable=False,
        vae_rope_boost=0, mask_attention=latest,
    )
    entry = refs.entries[0]
    effective = entry.attention_weight_map[0]
    assert effective[0, 0].item() == pytest.approx(4)
    assert effective[1, 1].item() == pytest.approx(-2)
    assert effective[0, 3].item() == pytest.approx(0)


def test_mask_invert_is_opt_in_and_affects_output_chain_and_composite():
    from ccc_krea2.modular_nodes.mask_node import CcCKrea2Mask

    source = torch.ones((1, 2, 3, 3))
    selection = torch.tensor([[[1.0, 0.0, 0.25], [0.0, 0.0, 1.0]]])
    node = CcCKrea2Mask()
    assert node.INPUT_TYPES()["required"]["invert"][1]["default"] is False
    original, plain_mask, plain_chain, plain_preview, _ = node.process(
        source, source="mask", mask=selection, boost=-10, invert=False,
    )
    _, inverse_mask, inverse_chain, inverse_preview, info = node.process(
        source, source="mask", mask=selection, boost=-10, invert=True,
    )
    torch.testing.assert_close(original, source)
    torch.testing.assert_close(plain_mask, selection)
    torch.testing.assert_close(inverse_mask, 1.0 - selection)
    torch.testing.assert_close(plain_chain.regions[0].mask, selection)
    torch.testing.assert_close(inverse_chain.regions[0].mask, 1.0 - selection)
    assert "inverted: True" in info
    # Selection and visualization are inverted, not only the mask socket.
    torch.testing.assert_close(plain_preview[0, 0, 0], torch.zeros(3))
    torch.testing.assert_close(inverse_preview[0, 0, 0], torch.ones(3))
    torch.testing.assert_close(inverse_preview[0, 0, 1], torch.zeros(3))


def test_inverted_mask_overrides_previous_boost_with_last_mask_wins():
    from ccc_krea2.modular_nodes.mask_node import CcCKrea2Mask
    from ccc_krea2.modular_nodes.reference_node import CcCKrea2Reference

    image = torch.ones((1, 2, 3, 3))
    first_mask = torch.tensor([[[1., 1., 0.], [0., 0., 0.]]])
    second_mask = torch.tensor([[[1., 0., 1.], [0., 0., 0.]]])
    mask_node = CcCKrea2Mask()
    _, _, first, _, _ = mask_node.process(
        image, source="mask", mask=first_mask, boost=3,
    )
    _, combined, final, composite, _ = mask_node.process(
        image, source="mask", mask=second_mask, boost=-10, invert=True,
        previous_mask_attention=first,
    )
    effective_second_mask = 1.0 - second_mask
    torch.testing.assert_close(combined, torch.maximum(first_mask, effective_second_mask))
    torch.testing.assert_close(final.regions[-1].mask, effective_second_mask)
    assert len(final.regions) == 2
    # Pixel (0,0) is excluded by inversion so earlier +3 remains.
    assert composite[0, 0, 0, 0].item() == pytest.approx(1.0)
    # Pixel (0,1) belongs to both but inverted -10 wins.
    assert composite[0, 0, 1, 0].item() == pytest.approx(0.0)

    refs, _ = CcCKrea2Reference().process(
        image=image, vae_rope_enable=True, vision_enable=False,
        vae_rope_boost=0, mask_attention=final,
    )
    weights = refs.entries[0].attention_weight_map
    assert weights[0, 0, 0].item() == pytest.approx(3.0)
    assert weights[0, 0, 1].item() == pytest.approx(-10.0
    assert weights[0, 1, 2].item() == pytest.approx(-10.0


def test_inverted_sam_mask_is_applied_after_detection(monkeypatch):
    from ccc_krea2.modular_nodes import mask_node as mask_module

    image = torch.ones((1, 2, 2, 3))
    detected = torch.tensor([[[1.0, 0.0], [0.0, 0.0]]])
    monkeypatch.setattr(mask_module, "_sam31_mask", lambda *args: detected)
    _, combined, chain, _, _ = mask_module.CcCKrea2Mask().process(
        image, source="sam3", prompt="person", sam_model=object(),
        sam_clip=object(), invert=True, boost=2,
    )
    torch.testing.assert_close(combined, 1.0 - detected)
    torch.testing.assert_close(chain.regions[0].mask, combined)


def test_hard_exclusion_survives_downsampling_to_reference_tokens():
    # A single excluded source pixel must not turn into a weak negative boost
    # when a 4x4 reference mask is encoded on a 2x2 token grid.
    regional = torch.zeros((1, 4, 4), dtype=torch.float32)
    regional[0, 0, 0] = -10.0
    bias = _compute_ref_attention_bias_patchified(
        boosts=[0.0], txt_len=2, ref_token_lens=[4], tgt_len=3,
        ref_token_grids=[(2, 2)], ref_attention_maps=[regional],
        device=torch.device("cpu"), dtype=torch.float32,
    )
    assert torch.isneginf(bias[0, 0, 6:, 2]).all()
    assert (bias[0, 0, 6:, 3:6] == 0).all()


def test_non_exclusion_regional_boosts_still_average_to_reference_tokens():
    regional = torch.zeros((1, 4, 4), dtype=torch.float32)
    regional[0, 0, 0] = 4.0
    bias = _compute_ref_attention_bias_patchified(
        boosts=[0.0], txt_len=2, ref_token_lens=[4], tgt_len=3,
        ref_token_grids=[(2, 2)], ref_attention_maps=[regional],
        device=torch.device("cpu"), dtype=torch.float32,
    )
    expected = math.log(1.9)
    torch.testing.assert_close(
        bias[0, 0, 6:, 2], torch.full((3,), expected)
    )
    assert (bias[0, 0, 6:, 3:6] == 0).all()


def test_positive_ten_matches_legacy_ten_multiplier_for_full_reference():
    # Legacy boost=10 used log(10) on target->reference attention.
    # The signed +10 must retain that exact upper endpoint.
    bias = bias_for(boosts=[10.0])
    torch.testing.assert_close(
        bias[0, 0, 7:, 3:7],
        torch.full((8, 4), math.log(10.0)),
    )


def test_positive_ten_regional_full_mask_matches_global_boost():
    region = torch.full((1, 16, 16), 10.0)
    regional = _compute_ref_attention_bias_patchified(
        boosts=[0.0], txt_len=3, ref_token_lens=[4], tgt_len=8,
        ref_token_grids=[(2, 2)], ref_attention_maps=[region],
        device=torch.device("cpu"), dtype=torch.float32,
    )
    global_bias = bias_for(boosts=[10.0])
    torch.testing.assert_close(regional, global_bias)


def test_positive_ten_regional_token_block_preserves_full_strength():
    region = torch.zeros((1, 16, 16), dtype=torch.float32)
    region[:, :8, :8] = 10.0
    bias = _compute_ref_attention_bias_patchified(
        boosts=[0.0], txt_len=3, ref_token_lens=[4], tgt_len=8,
        ref_token_grids=[(2, 2)], ref_attention_maps=[region],
        device=torch.device("cpu"), dtype=torch.float32,
    )
    torch.testing.assert_close(bias[0, 0, 7:, 3], torch.full((8,), math.log(10.0)))
    assert (bias[0, 0, 7:, 4:7] == 0).all()


def test_vision_mask_attenuates_before_qwen_resize_and_keeps_visual_boost():
    from ccc_krea2.modular_nodes.mask_node import CcCKrea2Mask
    from ccc_krea2.modular_nodes.reference_node import CcCKrea2Reference

    image = torch.ones((1, 4, 4, 3))
    half = torch.zeros((1, 4, 4))
    half[:, :, :2] = 1
    mask_chain = CcCKrea2Mask().process(
        image, source="mask", mask=half, boost=-5, composite_color="#000000",
    )[2]
    references, _ = CcCKrea2Reference().process(
        image=image, mask_attention=mask_chain,
        vae_rope_enable=True, vision_enable=True, vision_resize=False,
    )
    assert references.entries[0].attention_weight_map[0, 0, 0].item() == -5
    vision = references.entries[1].image
    torch.testing.assert_close(vision[:, :, :2], torch.full_like(vision[:, :, :2], 0.5))
    torch.testing.assert_close(vision[:, :, 2:], torch.ones_like(vision[:, :, 2:]))
    assert "vision_instruction" not in CcCKrea2Reference.INPUT_TYPES()["required"]


def test_vision_mask_chains_last_region_wins_and_positive_is_neutral():
    from ccc_krea2.modular_nodes.mask_node import CcCKrea2Mask
    from ccc_krea2.modular_nodes.reference_node import CcCKrea2Reference

    image = torch.ones((1, 4, 4, 3))
    first = torch.zeros((1, 4, 4)); first[:, :, :2] = 1
    second = torch.zeros((1, 4, 4)); second[:, 1:3, 1:3] = 1
    node = CcCKrea2Mask()
    chain = node.process(image, source="mask", mask=first, boost=-10)[2]
    chain = node.process(image, source="mask", mask=second, boost=5,
                         previous_mask_attention=chain)[2]
    refs, _ = CcCKrea2Reference().process(
        image=image, mask_attention=chain, vae_rope_enable=False,
        vision_enable=True, vision_resize=False,
    )
    result = refs.entries[0].image
    assert result[0, 0, 0, 0].item() == pytest.approx(0)
    assert result[0, 1, 1, 0].item() == pytest.approx(1)
    assert result[0, 0, 3, 0].item() == pytest.approx(1)


def test_vision_minus_ten_uses_composite_color_and_zero_to_positive_unchanged():
    from ccc_krea2.modular_nodes.mask_node import CcCKrea2Mask
    from ccc_krea2.modular_nodes.reference_node import CcCKrea2Reference

    image = torch.ones((1, 4, 4, 3))
    selected = torch.zeros((1, 4, 4)); selected[:, :, :2] = 1
    chain = CcCKrea2Mask().process(
        image, source="mask", mask=selected, boost=-10, composite_color="#FF0000",
    )[2]
    refs, _ = CcCKrea2Reference().process(
        image=image, mask_attention=chain, vae_rope_enable=False,
        vision_enable=True, vision_resize=False,
    )
    result = refs.entries[0].image
    torch.testing.assert_close(result[0, 0, 0], torch.tensor([1., 0., 0.]))
    torch.testing.assert_close(result[0, 0, 3], torch.ones(3))
