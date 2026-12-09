"""Tests for the shared Krea geometry library."""

from ccc_krea2.krea_geometry import (
    DEFAULT_KREA_PRESET_SIZE,
    KREA_MIN_SIDE,
    KREA_MAX_SIDE,
    KREA_ALIGNMENT,
    KREA_ASPECT_RATIOS,
    KREA_DEFAULT_ASPECT_RATIO,
    KREA_DEFAULT_MEGAPIXELS,
    preset_mp_geometry,
    preset_mp_limits,
    KREA_PRESET_GEOMETRIES,
    KREA_PRESET_SIZES,
    preset_geometry,
    resolve_krea_geometry,
    resolve_krea_fixed_geometry,
    resolve_krea_from_image_geometry,
)
from ccc_krea2.modular_nodes.latent_node import CcCKrea2Latent
from ccc_krea2.t2i import CcCKrea2TextToImage


def test_shared_krea_presets_are_the_node_source_of_truth():
    latent_required = CcCKrea2Latent.INPUT_TYPES()["required"]
    t2i_required = CcCKrea2TextToImage.INPUT_TYPES()["required"]

    assert latent_required["aspect_ratio"][0] == tuple(KREA_ASPECT_RATIOS)
    assert latent_required["aspect_ratio"][1]["default"] == KREA_DEFAULT_ASPECT_RATIO
    assert latent_required["megapixels"][1]["default"] == KREA_DEFAULT_MEGAPIXELS
    assert "preset_size" not in latent_required
    assert t2i_required["aspect_ratio"][0] == tuple(KREA_ASPECT_RATIOS)
    assert t2i_required["aspect_ratio"][1]["default"] == KREA_DEFAULT_ASPECT_RATIO
    assert t2i_required["megapixels"][1]["default"] == KREA_DEFAULT_MEGAPIXELS
    assert "preset_size" not in t2i_required


def test_shared_krea_preset_resolution():
    assert preset_geometry("1024 x 1024 | 1:1 | ~1.05 MP") == (1024, 1024)
    assert preset_geometry("2048 x 1152 | 16:9 | ~2.36 MP") == (2048, 1152)
    assert len(KREA_PRESET_SIZES) == len(KREA_PRESET_GEOMETRIES)


def test_shared_krea_fixed_geometry_resolution():
    assert resolve_krea_geometry(1328, 752, "preserve_aspect_krea_bounds") == (1808, 1024)
    assert resolve_krea_geometry(1328, 752, "nearest_krea_aspect") == (2048, 1152)


def test_shared_preset_sides_respect_krea_limits():
    assert (KREA_MIN_SIDE, KREA_MAX_SIDE, KREA_ALIGNMENT) == (1024, 2048, 16)
    for width, height in KREA_PRESET_GEOMETRIES.values():
        assert KREA_MIN_SIDE <= width <= KREA_MAX_SIDE
        assert KREA_MIN_SIDE <= height <= KREA_MAX_SIDE
        assert width % KREA_ALIGNMENT == height % KREA_ALIGNMENT == 0



def test_mp_presets_never_exceed_krea_limits():
    for aspect in KREA_ASPECT_RATIOS:
        low, high = preset_mp_limits(aspect)
        assert 1.0 <= low <= high <= 4.0
        for requested in (0, low, 2, high, 4, 100):
            width, height = preset_mp_geometry(aspect, requested)
            assert KREA_MIN_SIDE <= width <= KREA_MAX_SIDE
            assert KREA_MIN_SIDE <= height <= KREA_MAX_SIDE
            assert width % KREA_ALIGNMENT == height % KREA_ALIGNMENT == 0


def test_mp_preset_known_shapes():
    assert preset_mp_geometry("1:1", 4) == (2048, 2048)
    assert preset_mp_geometry("16:9", 4) == (2048, 1152)
    assert preset_mp_geometry("9:16", 4) == (1152, 2048)
    assert preset_mp_geometry("4:3", 4) == (2048, 1536)


def test_mp_preset_rejects_bad_inputs():
    import pytest
    with pytest.raises(ValueError, match="Unsupported aspect ratio"):
        preset_mp_geometry("21:9", 2.0)
    with pytest.raises(ValueError, match="finite"):
        preset_mp_geometry("1:1", float("nan"))


def test_fixed_rejects_outside_bounds_before_rounding():
    import pytest
    for value, axis in ((1000, "width"), (2050, "height"), (0, "width")):
        with pytest.raises(ValueError, match=f"Invalid fixed {axis}: {value} px"):
            resolve_krea_fixed_geometry(value, 1024) if axis == "width" else resolve_krea_fixed_geometry(1024, value)


def test_fixed_rounds_to_nearest_sixteen_with_ties_up():
    assert resolve_krea_fixed_geometry(1300, 1308) == (1296, 1312)
    assert resolve_krea_fixed_geometry(1320, 1927) == (1328, 1920)
    assert resolve_krea_fixed_geometry(1930, 2048) == (1936, 2048)


def test_fixed_widgets_respect_shared_limits():
    for node in (CcCKrea2Latent, CcCKrea2TextToImage):
        required = node.INPUT_TYPES()["required"]
        for axis in ("width", "height"):
            widget = required[axis][1]
            assert (widget["min"], widget["max"], widget["step"]) == (KREA_MIN_SIDE, KREA_MAX_SIDE, KREA_ALIGNMENT)


def test_from_image_downscales_longest_side_and_aligns_proportionally():
    assert resolve_krea_from_image_geometry(3000, 1800) == (2048, 1232)
    assert resolve_krea_from_image_geometry(1800, 3000) == (1232, 2048)
    assert resolve_krea_from_image_geometry(4000, 4000) == (2048, 2048)


def test_from_image_aligns_both_sides_when_no_downscale_needed():
    assert resolve_krea_from_image_geometry(1531, 1187) == (1536, 1184)
    assert resolve_krea_from_image_geometry(1024, 2048) == (1024, 2048)


def test_from_image_clamps_minimum_side_without_upscaling_other_dimension():
    assert resolve_krea_from_image_geometry(1920, 900) == (1920, 1024)
    assert resolve_krea_from_image_geometry(400, 800) == (1024, 1024)
    assert resolve_krea_from_image_geometry(4000, 1000) == (2048, 1024)


def test_from_image_disallows_nonpositive_source_geometry():
    import pytest
    with pytest.raises(ValueError, match="greater than zero"):
        resolve_krea_from_image_geometry(0, 2000)


def test_legacy_geometry_policy_widget_removed_from_both_nodes():
    assert "geometry_policy" not in CcCKrea2Latent.INPUT_TYPES()["required"]
    assert "geometry_policy" not in CcCKrea2TextToImage.INPUT_TYPES()["required"]
