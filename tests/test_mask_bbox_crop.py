"""Behavior contracts for Mask BBox Crop (CPU only)."""

import pytest
import torch

from ccc_krea2.modular_nodes.mask_bbox_crop_node import CcCKrea2MaskBBoxCrop
from ccc_krea2.nodes import NODE_CLASS_MAPPINGS


def test_registration_and_output_types():
    assert NODE_CLASS_MAPPINGS["CcCKrea2MaskBBoxCrop"] is CcCKrea2MaskBBoxCrop
    assert CcCKrea2MaskBBoxCrop.RETURN_TYPES[:3] == ("IMAGE", "MASK", "MASK")


def test_crop_and_bbox_mask_keep_source_coordinates():
    image = torch.arange(10 * 12 * 3, dtype=torch.float32).reshape(1, 10, 12, 3)
    mask = torch.zeros((1, 10, 12))
    mask[0, 3:6, 4:7] = 0.7
    result = CcCKrea2MaskBBoxCrop().process(
        image, mask, grow_left=2, grow_right=3, grow_up=1, grow_down=2
    )
    cropped, cropped_mask, bbox, x, y, width, height = result
    assert (x, y, width, height) == (2, 2, 8, 6)
    torch.testing.assert_close(cropped, image[:, 2:8, 2:10, :])
    torch.testing.assert_close(cropped_mask, mask[:, 2:8, 2:10])
    expected_bbox = torch.zeros_like(mask)
    expected_bbox[:, 2:8, 2:10] = 1
    torch.testing.assert_close(bbox, expected_bbox)
    assert cropped_mask[0, 1, 2].item() == pytest.approx(0.7)


def test_growth_clamps_to_image_without_padding():
    image = torch.zeros((1, 6, 7, 3))
    mask = torch.zeros((6, 7))
    mask[0, 0] = 1
    cropped, cropped_mask, bbox, x, y, w, h = CcCKrea2MaskBBoxCrop().process(
        image, mask, 200, 300, 100, 200
    )
    assert (x, y, w, h) == (0, 0, 7, 6)
    assert cropped.shape == (1, 6, 7, 3)
    assert cropped_mask.shape == bbox.shape == (1, 6, 7)


def test_empty_mask_returns_full_image_and_empty_cropped_mask():
    image = torch.zeros((1, 3, 5, 3))
    mask = torch.zeros((1, 3, 5))
    cropped, cropped_mask, bbox, x, y, w, h = CcCKrea2MaskBBoxCrop().process(image, mask)
    assert (x, y, w, h) == (0, 0, 5, 3)
    assert cropped is not None and cropped.shape == image.shape
    assert not cropped_mask.any()
    assert bbox.all()


def test_batch_uses_union_and_preserves_every_mask():
    image = torch.zeros((2, 6, 7, 3))
    masks = torch.zeros((2, 6, 7))
    masks[0, 1, 1] = 0.5
    masks[1, 4, 5] = 1.0
    cropped, cropped_mask, bbox, x, y, w, h = CcCKrea2MaskBBoxCrop().process(image, masks)
    assert (x, y, w, h) == (1, 1, 5, 4)
    assert cropped.shape == (2, 4, 5, 3)
    assert cropped_mask.shape == (2, 4, 5)
    assert bbox.shape == (2, 6, 7)
    assert bbox[:, 1:5, 1:6].all()


def test_batch_can_broadcast_one_mask():
    image = torch.zeros((2, 8, 8, 3))
    mask = torch.zeros((8, 8))
    mask[2:4, 3:6] = 1
    cropped, cropped_mask, bbox, *_ = CcCKrea2MaskBBoxCrop().process(image, mask)
    assert cropped.shape[0] == cropped_mask.shape[0] == bbox.shape[0] == 2


def test_rejects_spatial_mismatch():
    with pytest.raises(ValueError, match="sizes must match"):
        CcCKrea2MaskBBoxCrop().process(torch.zeros((1, 4, 8, 3)), torch.zeros((4, 7)))


def test_rejects_negative_growth():
    with pytest.raises(ValueError, match="grow_left"):
        CcCKrea2MaskBBoxCrop().process(torch.zeros((1, 4, 8, 3)), torch.ones((4, 8)), -1)
