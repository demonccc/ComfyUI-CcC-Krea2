"""Shared Krea/Krea2 pixel geometry presets and resolution helpers."""

import math
from typing import Tuple


GEOMETRY_POLICIES = ("nearest_krea_aspect", "preserve_aspect_krea_bounds")

KREA_MIN_SIDE = 1024
KREA_MAX_SIDE = 2048
KREA_ALIGNMENT = 16
KREA_MP_UNIT = 1024 * 1024
KREA_ASPECT_RATIOS = {
    "1:1": (1, 1),
    "4:3": (4, 3),
    "3:4": (3, 4),
    "3:2": (3, 2),
    "2:3": (2, 3),
    "16:9": (16, 9),
    "9:16": (9, 16),
}
KREA_DEFAULT_ASPECT_RATIO = "1:1"
KREA_DEFAULT_MEGAPIXELS = 1.0

KREA_PRESET_GEOMETRIES = {
    "1024 x 1024 | 1:1 | ~1.05 MP": (1024, 1024),
    "1536 x 1024 | 3:2 | ~1.57 MP": (1536, 1024),
    "1024 x 1536 | 2:3 | ~1.57 MP": (1024, 1536),
    "1536 x 1152 | 4:3 | ~1.77 MP": (1536, 1152),
    "1152 x 1536 | 3:4 | ~1.77 MP": (1152, 1536),
    "2048 x 1536 | 4:3 | ~3.15 MP": (2048, 1536),
    "1536 x 2048 | 3:4 | ~3.15 MP": (1536, 2048),
    "2048 x 1152 | 16:9 | ~2.36 MP": (2048, 1152),
    "1152 x 2048 | 9:16 | ~2.36 MP": (1152, 2048),
    "2048 x 2048 | 1:1 | ~4.19 MP": (2048, 2048),
}

KREA_PRESET_SIZES = tuple(KREA_PRESET_GEOMETRIES)
DEFAULT_KREA_PRESET_SIZE = "1024 x 1024 | 1:1 | ~1.05 MP"


def align_dimension(value: float) -> int:
    """Align a pixel dimension to Krea's /16 pixel grid."""
    return max(KREA_ALIGNMENT, int(round(float(value) / float(KREA_ALIGNMENT))) * KREA_ALIGNMENT)


def align_geometry(width: float, height: float) -> Tuple[int, int]:
    """Align width and height to the shared /16 Krea pixel grid."""
    return align_dimension(width), align_dimension(height)


def preset_geometry(preset_size: str) -> Tuple[int, int]:
    """Resolve a curated Krea preset label into pixel width and height."""
    try:
        width, height = KREA_PRESET_GEOMETRIES[preset_size]
        if not (KREA_MIN_SIDE <= width <= KREA_MAX_SIDE and KREA_MIN_SIDE <= height <= KREA_MAX_SIDE):
            raise ValueError(f"[Krea2 CcC] Preset dimensions must be within {KREA_MIN_SIDE}..{KREA_MAX_SIDE} px per side.")
        return width, height
    except KeyError as exc:
        raise ValueError(
            f"[Krea2 CcC] Invalid Krea preset size '{preset_size}'. "
            f"Expected one of: {', '.join(KREA_PRESET_SIZES)}."
        ) from exc


def resolve_krea_from_image_geometry(width: int, height: int) -> Tuple[int, int]:
    """Fit source dimensions into Krea bounds with proportional downscaling.

    If the longest side exceeds 2048, reduce both sides by the same factor.
    Independently align each side to /16 and clamp to the 1024..2048 range.
    Very wide/tall images may lose aspect accuracy when the short side is clamped.
    """
    width, height = int(width), int(height)
    if width <= 0 or height <= 0:
        raise ValueError("[Krea2 CcC] From Image dimensions must be greater than zero.")
    scale = min(1.0, KREA_MAX_SIDE / float(max(width, height)))
    target_w = align_dimension(width * scale)
    target_h = align_dimension(height * scale)
    return (
        max(KREA_MIN_SIDE, min(KREA_MAX_SIDE, target_w)),
        max(KREA_MIN_SIDE, min(KREA_MAX_SIDE, target_h)),
    )


def resolve_krea_fixed_dimension(value: int, name: str) -> int:
    """Validate an externally supplied Fixed dimension, then round to nearest /16.

    A midpoint (8 px) rounds upward. Do not clamp out-of-range values:
    callers need to know that their connected node produced an invalid size.
    """
    value = int(value)
    if value < KREA_MIN_SIDE or value > KREA_MAX_SIDE:
        raise ValueError(
            f"[Krea2 CcC] Invalid fixed {name}: {value} px. "
            f"Allowed range: {KREA_MIN_SIDE}..{KREA_MAX_SIDE} px per side."
        )
    return ((value + KREA_ALIGNMENT // 2) // KREA_ALIGNMENT) * KREA_ALIGNMENT


def resolve_krea_fixed_geometry(width: int, height: int) -> Tuple[int, int]:
    """Normalize Fixed width and height independently, without an aspect policy."""
    return (
        resolve_krea_fixed_dimension(width, "width"),
        resolve_krea_fixed_dimension(height, "height"),
    )


def preset_mp_limits(aspect_ratio: str) -> Tuple[float, float]:
    """Return feasible MP bounds (1024² units) for a Krea aspect ratio."""
    if aspect_ratio not in KREA_ASPECT_RATIOS:
        raise ValueError(f"[Krea2 CcC] Unsupported aspect ratio: {aspect_ratio!r}.")
    a, b = KREA_ASPECT_RATIOS[aspect_ratio]
    ratio = a / b
    limit_ratio = max(ratio, 1.0 / ratio)
    return (KREA_MIN_SIDE * KREA_MIN_SIDE * limit_ratio / KREA_MP_UNIT,
            KREA_MAX_SIDE * KREA_MAX_SIDE / limit_ratio / KREA_MP_UNIT)


def preset_mp_geometry(aspect_ratio: str, megapixels: float) -> Tuple[int, int]:
    """Generate /16-aligned geometry; clamp MP to the supported per-side bounds.

    MP is measured in multiples of 1024² pixels, so 2048² is exactly 4 MP.
    """
    minimum, maximum = preset_mp_limits(aspect_ratio)
    requested = float(megapixels)
    if not math.isfinite(requested):
        raise ValueError("[Krea2 CcC] Megapixels must be finite.")
    requested = max(minimum, min(maximum, requested))
    a, b = KREA_ASPECT_RATIOS[aspect_ratio]
    ratio = a / b
    pixels = requested * KREA_MP_UNIT
    width = math.sqrt(pixels * ratio)
    height = math.sqrt(pixels / ratio)
    target_w = max(KREA_MIN_SIDE, min(KREA_MAX_SIDE, align_dimension(width)))
    target_h = max(KREA_MIN_SIDE, min(KREA_MAX_SIDE, align_dimension(height)))
    return target_w, target_h


def nearest_krea_geometry(width: int, height: int) -> Tuple[int, int]:
    """Choose the curated Krea preset closest to the requested aspect and size."""
    if width <= 0 or height <= 0:
        raise ValueError("[Krea2 CcC] Source geometry must be greater than zero.")

    source_ratio = width / float(height)

    def score(geometry: Tuple[int, int]) -> Tuple[float, float]:
        candidate_w, candidate_h = geometry
        candidate_ratio = candidate_w / float(candidate_h)
        ratio_error = abs((candidate_ratio / source_ratio) - 1.0)
        size_error = (
            abs(candidate_w - width) / float(max(1, width))
            + abs(candidate_h - height) / float(max(1, height))
        )
        return ratio_error, size_error

    return min(KREA_PRESET_GEOMETRIES.values(), key=score)


def preserve_aspect_krea_bounds(width: int, height: int) -> Tuple[int, int]:
    """Preserve aspect ratio while fitting both axes inside Krea's supported bounds."""
    if width <= 0 or height <= 0:
        raise ValueError("[Krea2 CcC] Source geometry must be greater than zero.")

    lower_scale = max(
        KREA_MIN_SIDE / float(width),
        KREA_MIN_SIDE / float(height),
    )
    upper_scale = min(
        KREA_MAX_SIDE / float(width),
        KREA_MAX_SIDE / float(height),
    )

    if lower_scale > upper_scale:
        raise ValueError(
            "[Krea2 CcC] preserve_aspect_krea_bounds cannot fit this aspect ratio "
            f"inside {KREA_MIN_SIDE}..{KREA_MAX_SIDE} px on both axes. "
            "Use nearest_krea_aspect or choose another source geometry."
        )

    scale = min(max(1.0, lower_scale), upper_scale)
    target_w, target_h = align_geometry(width * scale, height * scale)
    target_w = min(KREA_MAX_SIDE, max(KREA_MIN_SIDE, target_w))
    target_h = min(KREA_MAX_SIDE, max(KREA_MIN_SIDE, target_h))
    return target_w, target_h


def resolve_krea_geometry(
    width: int,
    height: int,
    geometry_policy: str,
) -> Tuple[int, int]:
    """Resolve an arbitrary requested geometry through a shared Krea policy."""
    if geometry_policy == "nearest_krea_aspect":
        return nearest_krea_geometry(width, height)
    if geometry_policy == "preserve_aspect_krea_bounds":
        return preserve_aspect_krea_bounds(width, height)

    raise ValueError(
        f"[Krea2 CcC] Invalid geometry_policy '{geometry_policy}'. "
        f"Expected one of: {', '.join(GEOMETRY_POLICIES)}."
    )
