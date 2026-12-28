"""Regression tests: spatial masks must not recolor source RGB."""
import torch

from ccc_krea2.vision_spatial_mask import (
    _patch_visibility, _post_block, _post_merged, _weighted_key_attention, region_visibility_map,
)
from ccc_krea2.modular_nodes.mask_node import AttentionRegion


def test_visibility_last_region_wins_and_negative_scale():
    image = torch.rand(1, 64, 64, 3)
    head = torch.zeros(1, 64, 64)
    head[:, :32, :] = 1.0
    face = torch.zeros_like(head)
    face[:, :16, :16] = 1.0
    visibility = region_visibility_map(image, [
        AttentionRegion(head, -5), AttentionRegion(face, -10),
    ])
    assert torch.all(visibility[:, :16, :16] == 0)
    assert torch.all(visibility[:, 16:32, :] == 0.5)
    assert torch.all(visibility[:, 32:, :] == 1)
    assert image.shape == (1, 64, 64, 3)


def test_positive_boost_never_alters_qwen_visibility():
    image = torch.rand(1, 64, 64, 3)
    mask = torch.ones(1, 64, 64)
    for boost in (0, 1, 5, 10):
        assert torch.all(region_visibility_map(image, [AttentionRegion(mask, boost)]) == 1)


def test_qwen_patch_order_and_merged_visibility():
    mask = torch.ones(1, 64, 64)
    mask[:, :32, :32] = 0
    patches, merged = _patch_visibility(mask, torch.tensor([[1, 4, 4]]), "cpu")
    # Conservative halo includes any patch that may read hidden pixels
    # during Qwen's bilinear preprocessing.
    assert patches[:4].tolist() == [0] * 4
    assert patches[-1].item() == 1
    assert torch.count_nonzero(patches == 0) >= 4
    assert merged[0].item() == 0
    assert merged[-1].item() == 1


def test_hard_hidden_tokens_cannot_accumulate_between_blocks():
    input_features = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    visible = torch.tensor([0, 1, 1, 1], dtype=torch.float32)
    out = _post_block(None, (), input_features, visible)
    assert torch.all(out[0] == 0)
    assert torch.equal(out[1:], input_features[1:])


def test_merged_outputs_use_visibility_not_composite_rgb():
    features = torch.ones((4, 8))
    visibility = torch.tensor([0, 0.5, 1, 1])
    out = _post_merged(None, (), features, visibility)
    assert torch.all(out[0] == 0)
    assert torch.all(out[1] == 0.5)
    assert torch.all(out[2:] == 1)


def _attention(q, k, v, weights):
    return _weighted_key_attention(q, k, v, 1, torch.tensor(weights))


def test_hidden_region_changes_cannot_affect_visible_attention_outputs():
    """Invariant: replace *only* fully hidden input, visible tokens remain identical."""
    torch.manual_seed(100)
    q = torch.randn(1, 1, 4, 8)
    k = torch.randn(1, 1, 4, 8)
    v = torch.randn(1, 1, 4, 8)
    altered_k, altered_v = k.clone(), v.clone()
    altered_k[:, :, 0] = 1e4
    altered_v[:, :, 0] = -1e4

    reference = _attention(q, k, v, [0, 1, 1, 1])
    changed = _attention(q, altered_k, altered_v, [0, 1, 1, 1])
    torch.testing.assert_close(reference[:, 1:], changed[:, 1:], atol=1e-6, rtol=1e-6)

    # Without masking, altering the hidden patch must be observable.
    unmasked = _attention(q, altered_k, altered_v, [1, 1, 1, 1])
    assert not torch.allclose(reference[:, 1:], unmasked[:, 1:])


def test_partial_weights_attenuate_key_contributions_monotonically():
    q = torch.zeros(1, 1, 2, 4)
    k = torch.zeros_like(q)
    v = torch.zeros_like(q)
    v[:, :, 0, :] = 10
    blocked = _attention(q, k, v, [0, 1])
    partial = _attention(q, k, v, [0.5, 1])
    complete = _attention(q, k, v, [1, 1])
    assert torch.all(blocked == 0)
    assert torch.all((blocked < partial) & (partial < complete))
    torch.testing.assert_close(partial, torch.full_like(partial, 10/3), atol=1e-5, rtol=1e-5)


def test_all_hidden_keys_are_safe_and_return_zero():
    q = torch.randn(1, 2, 4, 8)
    out = _weighted_key_attention(q, q, q, 2, torch.zeros(4))
    assert out.shape == (1, 4, 16)
    assert torch.all(out == 0)
    assert torch.isfinite(out).all()


def test_visible_keys_unchanged_when_no_mask():
    q = torch.randn(1, 1, 4, 8)
    ref = torch.nn.functional.scaled_dot_product_attention(q, q, q)
    original = ref.transpose(1, 2).reshape(1, 4, 8)
    result = _attention(q, q, q, [1, 1, 1, 1])
    torch.testing.assert_close(original, result, atol=1e-6, rtol=1e-6)


def test_masked_vision_encoder_is_invariant_to_hidden_source_pixels(monkeypatch):
    """Integration fixture: patchify -> attention -> main merger + DeepStack.

    A real ComfyUI Qwen3-VL generation still needs a GPU smoke test.
    """
    import sys
    import types
    from ccc_krea2 import vision_spatial_mask as spatial
    import torch.nn as nn
    import torch.nn.functional as F

    def fake_qwen_processor(data, **kwargs):
        # Simulate Qwen's bilinear resize and 2x2-merge ordered 16px patches.
        resized = F.interpolate(
            data.permute(0, 3, 1, 2), size=(96, 96),
            mode="bilinear", align_corners=False,
        )
        grid = F.avg_pool2d(resized, kernel_size=16, stride=16)[0].permute(1, 2, 0)
        patches = grid.reshape(3, 2, 3, 2, 3).permute(0, 2, 1, 3, 4)
        return patches.reshape(-1, 3), torch.tensor([[1, 6, 6]])

    # A lightweight fake processor prevents this unit test from needing ComfyUI.
    comfy = sys.modules.get("comfy", types.ModuleType("comfy"))
    encoders = sys.modules.get("comfy.text_encoders", types.ModuleType("comfy.text_encoders"))
    qwen = types.ModuleType("comfy.text_encoders.qwen_vl")
    qwen.process_qwen2vl_images = fake_qwen_processor
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.text_encoders", encoders)
    monkeypatch.setitem(sys.modules, "comfy.text_encoders.qwen_vl", qwen)

    def regular_attention(q, k, v, heads, **kwargs):
        return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(1, q.shape[2], -1)

    class FakeVisionAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(8, 24, bias=True)
            self.proj = nn.Linear(8, 8)

        def forward(self, x, cu_seqlens=None, position_embeddings=None, optimized_attention=None):
            q, k, v = self.qkv(x).reshape(-1, 3, 8).unbind(1)
            q = q.reshape(1, 1, -1, 8)
            k = k.reshape(1, 1, -1, 8)
            v = v.reshape(1, 1, -1, 8)
            return self.proj(optimized_attention(q, k, v, 1, skip_reshape=True)[0])

    class FakeBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = FakeVisionAttention()

        def forward(self, x, optimized_attention=None):
            return x + self.attn(x, optimized_attention=optimized_attention)

    class FakeMerger(nn.Module):
        def forward(self, x):
            return x.reshape(-1, 4, x.shape[-1]).mean(dim=1)

    class FakeVisual(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_embed = nn.Linear(3, 8, bias=False)
            self.blocks = nn.ModuleList([FakeBlock()])
            self.merger = FakeMerger()
            self.deepstack_merger_list = nn.ModuleList([FakeMerger()])

        def forward(self, pixels, grid):
            x = self.patch_embed(pixels)
            x = x + torch.arange(x.shape[0]).float().unsqueeze(1) * 0.01
            x = self.blocks[0](x, optimized_attention=regular_attention)
            return self.merger(x), [self.deepstack_merger_list[0](x)]

    class FakeQwen:
        def __init__(self):
            self.visual = FakeVisual().eval()

    torch.manual_seed(44)
    model = FakeQwen()
    base = torch.rand(1, 64, 64, 3)
    changed = base.clone()
    changed[:, :32, :32] = torch.rand_like(changed[:, :32, :32])
    visibility = torch.ones(1, 64, 64)
    visibility[:, :32, :32] = 0

    def encode(image, mode="prompt"):
        state = {"masks": [visibility], "index": 0, "applied": 0,
                 "masked_patch_counts": [], "patch_stats": [],
                 "mode": mode, "edit_merged_visibility": [None]}
        token = spatial._ACTIVE.set(state)
        try:
            features, extras = spatial._spatial_preprocess(
                model, {"type": "image", "data": image}, torch.device("cpu")
            )
            return features, extras, state
        finally:
            spatial._ACTIVE.reset(token)

    a, a_extra, _ = encode(base)
    b, b_extra, _ = encode(changed)
    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)
    for left, right in zip(a_extra["deepstack"], b_extra["deepstack"]):
        torch.testing.assert_close(left, right, atol=1e-6, rtol=1e-6)

    visible_change = base.clone()
    visible_change[:, 48:, 48:] = 1.0 - visible_change[:, 48:, 48:]
    c, _, _ = encode(visible_change)
    assert not torch.allclose(a, c)

    # Edit uses attention-key exclusion and later drops fully blocked merged
    # tokens, without replacing patch embeddings by zero-valued placeholders.
    ed_a, ed_extra_a, st_a = encode(base, mode="edit")
    ed_b, ed_extra_b, st_b = encode(changed, mode="edit")
    keep = st_a["edit_merged_visibility"][0] > 0
    assert st_a["edit_merged_visibility"][0].numel() == ed_a.shape[0]
    assert bool((~keep).any()) and bool(keep.any())
    torch.testing.assert_close(ed_a[keep], ed_b[keep], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(
        ed_extra_a["deepstack"][0][keep],
        ed_extra_b["deepstack"][0][keep],
        atol=1e-6, rtol=1e-6,
    )
    # A blocked position remains an ordinary encoded feature until the
    # conditioning layer drops it; we never inject zero/gray placeholders.
    assert torch.count_nonzero(ed_a[~keep]) > 0
    assert st_a["edit_merged_visibility"][0].equal(st_b["edit_merged_visibility"][0])
    # Mixed 2x2 groups must not remain visible merely because their
    # average is positive. The strict Edit mask rejects any blocked patch.
    patches, average = spatial._patch_visibility(
        visibility, torch.tensor([[1, 6, 6]]), torch.device("cpu"),
        conservative_halo=True,
    )
    strict = patches.reshape(-1, 4).amin(dim=1)
    torch.testing.assert_close(st_a["edit_merged_visibility"][0], strict)
    assert torch.all(strict <= average)




def test_global_reference_boost_acts_as_first_full_image_mask():
    image = torch.zeros((1, 16, 16, 3))
    person = torch.zeros((1, 16, 16))
    person[:, 4:12, 4:12] = 1

    # Globally hide the image, then reveal the selected person at 100%.
    visible_person = region_visibility_map(
        image, [AttentionRegion(person, 10)], global_boost=-10
    )
    assert torch.all(visible_person[:, 4:12, 4:12] == 1)
    assert torch.all(visible_person[:, :4, :] == 0)
    assert torch.all(visible_person[:, :, :4] == 0)

    # A negative regional mask can hide the background without a global boost.
    background = 1 - person
    visible_person_by_exclusion = region_visibility_map(
        image, [AttentionRegion(background, -10)], global_boost=0
    )
    torch.testing.assert_close(visible_person, visible_person_by_exclusion)


def test_global_boost_controls_unmasked_vision_and_positive_is_neutral():
    image = torch.zeros((1, 8, 8, 3))
    assert torch.all(region_visibility_map(image, (), global_boost=-10) == 0)
    assert torch.all(region_visibility_map(image, (), global_boost=-5) == 0.5)
    assert torch.all(region_visibility_map(image, (), global_boost=-1) == 0.9)
    for value in (0, 1, 5, 10):
        assert torch.all(region_visibility_map(image, (), global_boost=value) == 1)


def test_last_region_overrides_even_when_it_restores_visibility():
    image = torch.zeros((1, 8, 8, 3))
    all_pixels = torch.ones((1, 8, 8))
    center = torch.zeros_like(all_pixels)
    center[:, 2:6, 2:6] = 1
    visibility = region_visibility_map(
        image, [AttentionRegion(all_pixels, -10), AttentionRegion(center, -2)],
        global_boost=10,
    )
    assert torch.all(visibility[:, 2:6, 2:6] == 0.8)
    assert torch.all(visibility[:, :2, :] == 0)


def test_reference_node_propagates_global_boost_to_vision_without_mask_chain():
    from ccc_krea2.modular_nodes.reference_node import CcCKrea2Reference
    image = torch.zeros((1, 16, 16, 3))
    chain, _ = CcCKrea2Reference().process(
        image=image, vae_rope_enable=True, vision_enable=True,
        vae_rope_boost=-5,
    )
    visual, vision = chain.entries
    assert visual.boost == -5
    assert torch.all(vision.vision_visibility_map == 0.5)


def test_reference_node_layers_masks_over_global_boost_for_both_paths():
    from ccc_krea2.modular_nodes.reference_node import CcCKrea2Reference
    from ccc_krea2.modular_nodes.mask_node import MaskChain
    image = torch.zeros((1, 16, 16, 3))
    person = torch.zeros((1, 16, 16))
    person[:, 4:12, 4:12] = 1
    chain = MaskChain(
        geometry=(1, 16, 16),
        combined=person,
        regions=(AttentionRegion(person, 10),),
    )
    references, _ = CcCKrea2Reference().process(
        image=image, vae_rope_enable=True, vision_enable=True,
        vae_rope_boost=-10, mask_attention=chain,
    )
    visual, vision = references.entries
    assert torch.all(vision.vision_visibility_map[:, :4, :] == 0)
    assert torch.all(vision.vision_visibility_map[:, 4:12, 4:12] == 1)
    assert torch.all(visual.attention_weight_map[:, :4, :] == -10)
    assert torch.all(visual.attention_weight_map[:, 4:12, 4:12] == 10)


def test_edit_merged_features_are_attenuated_continuously():
    from ccc_krea2.vision_spatial_mask import _post_edit_merged
    features = torch.full((4, 6), 10.0)
    visibility = torch.tensor([1.0, 0.5, 0.01, 0.0])
    weighted = _post_edit_merged(None, (), features, visibility)
    torch.testing.assert_close(weighted[0], torch.full((6,), 10.0))
    torch.testing.assert_close(weighted[1], torch.full((6,), 5.0))
    torch.testing.assert_close(weighted[2], torch.full((6,), 0.1))
    # Fully hidden rows are removed later rather than replaced with gray zeros.
    torch.testing.assert_close(weighted[3], features[3])


def test_edit_merger_weight_rejects_incompatible_feature_shapes():
    import pytest
    from ccc_krea2.vision_spatial_mask import _post_edit_merged
    with pytest.raises(ValueError, match="merger output"):
        _post_edit_merged(None, (), torch.ones((3, 4)), torch.ones(4))
