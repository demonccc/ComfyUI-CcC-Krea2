"""Krea2 Paint dynamic pad/crop/outpaint geometry and restoration tests."""

import pytest
import torch

from ccc_krea2.modular_nodes.paint_geometry_node import (
    CcCKrea2PaintRestore,
    prepare_paint_geometry,
    restore_paint_geometry,
)


def _image(height, width):
    image = torch.zeros((1, height, width, 3), dtype=torch.float32)
    image[..., 0] = 0.2
    image[..., 1] = 0.4
    image[..., 2] = 0.6
    return image


def _prepare(image, mask=None, fill="edge", **outpaint):
    return prepare_paint_geometry(image, mask, padding_fill=fill, **outpaint)


@pytest.mark.parametrize("height,width,target", [
    (1024, 1536, (1536, 1024)),
    (1500, 1000, (1024, 1504)),
    (1280, 720, (1024, 1280)),
    (400, 800, (1024, 1024)),
    (512, 512, (1024, 1024)),
])
def test_automatic_padding_is_minimal_and_preserves_source(height, width, target):
    image = _image(height, width)
    context, prepared, mask = _prepare(image)
    assert context["mode"] == "pad"
    assert (context["target_width"], context["target_height"]) == target
    x, y = context["transform"]["pad_left"], context["transform"]["pad_top"]
    torch.testing.assert_close(prepared[:, y:y + height, x:x + width], image)
    assert torch.all(mask == 0)
    torch.testing.assert_close(restore_paint_geometry(prepared, context), image)


def test_outpaint_disables_crop_and_preserves_requested_expansion():
    image = _image(1024, 1344)
    context, _, generated = _prepare(image, outpaint_right=128)
    assert context["mode"] == "pad"
    assert (context["target_width"], context["target_height"]) == (1472, 1024)
    assert torch.all(generated[:, :, :1344] == 0)
    assert torch.all(generated[:, :, 1344:] == 1)
    assert torch.all(context["working_krea_padding_mask"] == 0)
    restored = restore_paint_geometry(context["working_image"], context)
    assert restored.shape == (1, 1024, 1472, 3)


def test_outpaint_size_error_is_distinct_and_descriptive():
    with pytest.raises(ValueError, match="Outpaint Size Error") as error:
        _prepare(_image(1408, 1600), outpaint_left=256, outpaint_right=256)
    message = str(error.value)
    assert "Original image: 1600 x 1408 px" in message
    assert "Required canvas: 2112 x 1408 px" in message
    assert "outpaint canvas width (2112 px)" in message


def test_automatic_crop_uses_mask_near_source_edge():
    image = _image(1000, 2080)
    mask = torch.zeros((1, 1000, 2080))
    mask[:, 100:200, 2020:2079] = 1
    context, prepared, generated = _prepare(image, mask)
    assert context["mode"] == "crop"
    assert prepared.shape == (1, 1024, 2048, 3)
    assert context["transform"]["crop_x"] == 32
    assert generated.sum() == mask.sum()
    restored = restore_paint_geometry(prepared, context)
    torch.testing.assert_close(restored, image)


def test_automatic_crop_restores_only_masked_region_without_resizing():
    image = _image(1000, 2080)
    mask = torch.zeros((1, 1000, 2080))
    mask[:, 100:200, 2020:2079] = 1
    context, prepared, _ = _prepare(image, mask)
    context["restore_generated_mask"] = context["working_user_mask"]
    edited = prepared.clone()
    edited[:] = 1
    restored = restore_paint_geometry(edited, context)
    assert restored.shape == image.shape
    assert torch.all(restored[0, 150, 2050] == 1)
    torch.testing.assert_close(restored[0, 150, 100], image[0, 150, 100])
    torch.testing.assert_close(restored[0, 999, 2079], image[0, 999, 2079])


@pytest.mark.parametrize("height,width,expected_axis", [
    (1200, 2300, "width"),
    (2300, 1200, "height"),
    (2200, 2300, "width"),
])
def test_mask_bbox_larger_than_limit_returns_crop_error(height, width, expected_axis):
    image = _image(height, width)
    mask = torch.ones((1, height, width))
    with pytest.raises(ValueError, match="Automatic Crop Error") as error:
        _prepare(image, mask)
    message = str(error.value)
    assert f"mask bounding box {expected_axis}" in message
    assert "Mask bounding box:" in message
    assert "2048 x 2048 px" in message


def test_crop_errors_when_mask_cannot_fit_aligned_dimension():
    image = _image(2080, 1000)
    mask = torch.zeros((1, 2080, 1000))
    mask[:, 0:50, :] = 1
    with pytest.raises(ValueError, match="Available aligned crop: 1000 x 2048"):
        _prepare(image, mask)


def test_crop_of_narrow_oversized_image_uses_minimum_padding():
    image = _image(3000, 400)
    mask = torch.zeros((1, 3000, 400))
    mask[:, 1000:1400, 200:300] = 1
    context, prepared, _ = _prepare(image, mask)
    assert context["mode"] == "crop"
    assert prepared.shape == (1, 2048, 1024, 3)
    assert context["transform"]["pad_left"] == 312
    torch.testing.assert_close(restore_paint_geometry(prepared, context), image)


def test_cropping_requires_nonempty_mask():
    with pytest.raises(ValueError, match="non-empty mask"):
        _prepare(_image(1000, 2080))


def test_restore_ignores_stale_generated_mask_argument():
    image = _image(800, 800)
    context, prepared, _ = _prepare(image)
    stale_mask = torch.ones((1, *prepared.shape[1:3]))
    result = CcCKrea2PaintRestore().restore(
        image=prepared, paint_geometry=context, generated_mask=stale_mask,
    )[0]
    torch.testing.assert_close(result, image)
    assert "generated_mask" not in CcCKrea2PaintRestore.INPUT_TYPES().get("optional", {})
