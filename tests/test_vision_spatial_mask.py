"""Regression tests: spatial masks must not recolor source RGB."""
import torch

from ccc_krea2.vision_spatial_mask import (
    _patch_visibility, _post_block, _post_merged, _post_qkv, region_visibility_map,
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
    assert patches.tolist() == [0, 0, 0, 0] + [1] * 12
    assert merged.tolist() == [0, 1, 1, 1]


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


def test_hidden_patch_qkv_cannot_carry_positional_or_visual_content():
    # The model adds positional embeddings after patch_embed, before QKV.
    qkv = torch.arange(24, dtype=torch.float32).view(4, 6)
    visibility = torch.tensor([0.0, 0.5, 1.0, 1.0])
    masked = _post_qkv(None, (), qkv, visibility)
    assert torch.count_nonzero(masked[0]) == 0
    assert torch.equal(masked[1], qkv[1] * 0.5)
    assert torch.equal(masked[2:], qkv[2:])
