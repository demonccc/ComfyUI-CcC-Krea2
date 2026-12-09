"""Internal Paint geometry helpers plus Krea2 CcC Paint Restore."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch

from ..constants import NODE_CATEGORY
from ..krea_geometry import KREA_ALIGNMENT, KREA_MAX_SIDE, KREA_MIN_SIDE


PADDING_FILLS = ("edge", "reflect", "neutral", "white")

def _normalize_mask(mask: Optional[torch.Tensor], *, batch: int, height: int, width: int, device: torch.device) -> torch.Tensor:
    if mask is None:
        return torch.zeros((batch, height, width), device=device, dtype=torch.float32)
    value = mask
    while value.ndim > 3:
        value = value[:, 0]
    if value.ndim == 2:
        value = value.unsqueeze(0)
    if value.ndim != 3:
        raise ValueError(f"[Krea2 CcC Paint Geometry] MASK must be [H,W] or [B,H,W], got {tuple(value.shape)}.")
    value = value.to(device=device, dtype=torch.float32)
    if value.shape[0] == 1 and batch > 1:
        value = value.expand(batch, -1, -1)
    if value.shape[0] != batch:
        raise ValueError("[Krea2 CcC Paint Geometry] Mask batch must be 1 or match the image batch.")
    if value.shape[1:] != (height, width):
        import torch.nn.functional as F
        value = F.interpolate(value.unsqueeze(1), size=(height, width), mode="bilinear", align_corners=False).squeeze(1)
    return value.clamp(0.0, 1.0)


def _axis_split(delta: int, position: str) -> Tuple[int, int]:
    if delta < 0:
        raise ValueError("Paint geometry delta must be non-negative.")
    if position in ("left", "top"):
        return 0, delta
    if position in ("right", "bottom"):
        return delta, 0
    before = delta // 2
    return before, delta - before


def _reflect_indices(length: int, before: int, after: int, device: torch.device) -> torch.Tensor:
    coords = torch.arange(-before, length + after, device=device)
    if length <= 1:
        return torch.zeros_like(coords)
    period = 2 * length - 2
    folded = torch.remainder(coords, period)
    return torch.where(folded < length, folded, period - folded).long()


def _neutral_rgb(image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    keep = (1.0 - mask).unsqueeze(-1).to(image.dtype)
    count = keep.sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
    known_mean = (image * keep).sum(dim=(1, 2), keepdim=True) / count
    fallback = image.mean(dim=(1, 2), keepdim=True)
    valid = (keep.sum(dim=(1, 2), keepdim=True) > 0).to(image.dtype)
    return known_mean * valid + fallback * (1.0 - valid)


def _pad_image(image: torch.Tensor, mask: torch.Tensor, *, left: int, top: int, right: int, bottom: int, fill: str) -> torch.Tensor:
    if not any((left, top, right, bottom)):
        return image
    batch, height, width, channels = image.shape
    if fill == "edge":
        ys = torch.arange(-top, height + bottom, device=image.device).clamp(0, height - 1).long()
        xs = torch.arange(-left, width + right, device=image.device).clamp(0, width - 1).long()
        return image[:, ys][:, :, xs, :]
    if fill == "reflect":
        ys = _reflect_indices(height, top, bottom, image.device)
        xs = _reflect_indices(width, left, right, image.device)
        return image[:, ys][:, :, xs, :]
    target_h = height + top + bottom
    target_w = width + left + right
    if fill == "neutral":
        rgb = _neutral_rgb(image, mask)
        canvas = rgb.expand(batch, target_h, target_w, channels).clone()
    elif fill == "white":
        canvas = torch.ones((batch, target_h, target_w, channels), device=image.device, dtype=image.dtype)
    else:
        raise ValueError(f"[Krea2 CcC Paint Geometry] Invalid padding_fill '{fill}'. Expected one of: {', '.join(PADDING_FILLS)}.")
    canvas[:, top:top + height, left:left + width, :] = image
    return canvas


def _pad_mask(
    mask: torch.Tensor,
    *,
    left: int,
    top: int,
    right: int,
    bottom: int,
    fill_value: float = 1.0,
) -> torch.Tensor:
    if not any((left, top, right, bottom)):
        return mask
    batch, height, width = mask.shape
    canvas = torch.full(
        (batch, height + top + bottom, width + left + right),
        float(fill_value),
        device=mask.device,
        dtype=mask.dtype,
    )
    canvas[:, top:top + height, left:left + width] = mask
    return canvas


def _aligned_pad_dimension(value: int) -> int:
    return max(KREA_MIN_SIDE, ((value + KREA_ALIGNMENT - 1) // KREA_ALIGNMENT) * KREA_ALIGNMENT)


def _mask_bbox(mask: torch.Tensor) -> Optional[Tuple[int, int, int, int]]:
    """Union of every nonzero mask region across the batch, in source coordinates."""
    active = (mask > 0.0).any(dim=0)
    coords = active.nonzero(as_tuple=False)
    if coords.numel() == 0:
        return None
    top, left = coords.min(dim=0).values.tolist()
    bottom, right = coords.max(dim=0).values.tolist()
    return int(left), int(top), int(right) + 1, int(bottom) + 1


def _crop_origin(source: int, target: int, mask_start: int, mask_end: int) -> int:
    """Center on the mask where possible, without excluding any masked pixel."""
    desired = (mask_start + mask_end - target) // 2
    lower = max(0, mask_end - target)
    upper = min(source - target, mask_start)
    if lower > upper:
        raise ValueError("[Krea2 CcC Paint Prepare] Automatic Crop Error: mask bounding box cannot fit the selected crop.")
    return max(lower, min(upper, desired))


def _crop_geometry(image: torch.Tensor, mask: torch.Tensor):
    _, height, width, _ = image.shape
    bbox = _mask_bbox(mask)
    if bbox is None:
        raise ValueError(
            "[Krea2 CcC Paint Prepare] Automatic Crop Error: a non-empty mask "
            "is required to locate the crop for an image larger than the maximum Krea side."
        )
    left, top, right, bottom = bbox
    bbox_width, bbox_height = right - left, bottom - top
    too_large = []
    if bbox_width > KREA_MAX_SIDE:
        too_large.append(f"mask bounding box width ({bbox_width} px)")
    if bbox_height > KREA_MAX_SIDE:
        too_large.append(f"mask bounding box height ({bbox_height} px)")
    if too_large:
        raise ValueError(
            "[Krea2 CcC Paint Prepare] Automatic Crop Error. "
            f"Mask bounding box: {bbox_width} x {bbox_height} px. "
            f"Maximum supported dimensions: {KREA_MAX_SIDE} x {KREA_MAX_SIDE} px. "
            + " and ".join(too_large)
            + f" exceeds the maximum of {KREA_MAX_SIDE} px. "
            "Automatic crop cannot contain the entire mask bounding box."
        )

    crop_w = min(KREA_MAX_SIDE, (width // KREA_ALIGNMENT) * KREA_ALIGNMENT) if width >= KREA_MIN_SIDE else width
    crop_h = min(KREA_MAX_SIDE, (height // KREA_ALIGNMENT) * KREA_ALIGNMENT) if height >= KREA_MIN_SIDE else height
    if bbox_width > crop_w or bbox_height > crop_h:
        raise ValueError(
            "[Krea2 CcC Paint Prepare] Automatic Crop Error. "
            f"Mask bounding box: {bbox_width} x {bbox_height} px. "
            f"Available aligned crop: {crop_w} x {crop_h} px. "
            "The mask bounding box does not fit the available crop without losing pixels."
        )
    crop_x = _crop_origin(width, crop_w, left, right)
    crop_y = _crop_origin(height, crop_h, top, bottom)
    return crop_x, crop_y, crop_w, crop_h, (bbox_width, bbox_height)


def prepare_paint_geometry(
    image: torch.Tensor,
    mask: Optional[torch.Tensor],
    *,
    padding_fill: str,
    outpaint_left: int = 0,
    outpaint_top: int = 0,
    outpaint_right: int = 0,
    outpaint_bottom: int = 0,
) -> Tuple[Dict[str, Any], torch.Tensor, torch.Tensor]:
    if image.ndim != 4 or image.shape[-1] < 3:
        raise ValueError("[Krea2 CcC Paint Prepare] IMAGE must be [B,H,W,C] with at least 3 channels.")
    if min(outpaint_left, outpaint_top, outpaint_right, outpaint_bottom) < 0:
        raise ValueError("[Krea2 CcC Paint Prepare] Outpaint dimensions cannot be negative.")
    if padding_fill not in PADDING_FILLS:
        raise ValueError(f"[Krea2 CcC Paint Prepare] Invalid padding_fill '{padding_fill}'.")

    source = image[..., :3].float().clamp(0.0, 1.0)
    batch, source_h, source_w, _ = source.shape
    source_mask = _normalize_mask(mask, batch=batch, height=source_h, width=source_w, device=source.device)
    expansion = {
        "left": int(outpaint_left), "top": int(outpaint_top),
        "right": int(outpaint_right), "bottom": int(outpaint_bottom),
    }
    has_outpaint = any(expansion.values())
    base_w = source_w + expansion["left"] + expansion["right"]
    base_h = source_h + expansion["top"] + expansion["bottom"]

    # Requested outpainting has priority: it must never be silently cropped.
    if has_outpaint and (base_w > KREA_MAX_SIDE or base_h > KREA_MAX_SIDE):
        failures = []
        if base_w > KREA_MAX_SIDE:
            failures.append(f"outpaint canvas width ({base_w} px)")
        if base_h > KREA_MAX_SIDE:
            failures.append(f"outpaint canvas height ({base_h} px)")
        raise ValueError(
            "[Krea2 CcC Paint Prepare] Outpaint Size Error. "
            f"Original image: {source_w} x {source_h} px. "
            f"Requested outpaint: left={expansion['left']}, top={expansion['top']}, "
            f"right={expansion['right']}, bottom={expansion['bottom']} px. "
            f"Required canvas: {base_w} x {base_h} px. "
            f"Maximum supported dimensions: {KREA_MAX_SIDE} x {KREA_MAX_SIDE} px. "
            + " and ".join(failures) + f" exceeds the maximum of {KREA_MAX_SIDE} px. "
            "Outpainting disables automatic crop; reduce the requested expansion."
        )

    mode = "crop" if not has_outpaint and max(source_w, source_h) > KREA_MAX_SIDE else "pad"
    crop_transform = {}
    bbox_size = None
    if mode == "crop":
        crop_x, crop_y, crop_w, crop_h, bbox_size = _crop_geometry(source, source_mask)
        base_image = source[:, crop_y:crop_y + crop_h, crop_x:crop_x + crop_w, :]
        base_user_mask = source_mask[:, crop_y:crop_y + crop_h, crop_x:crop_x + crop_w]
        base_expansion_mask = torch.zeros_like(base_user_mask)
        base_w, base_h = crop_w, crop_h
        crop_transform = {"crop_x": crop_x, "crop_y": crop_y, "crop_width": crop_w, "crop_height": crop_h}
    else:
        base_image = _pad_image(
            source, source_mask,
            left=expansion["left"], top=expansion["top"],
            right=expansion["right"], bottom=expansion["bottom"],
            fill=padding_fill,
        )
        base_user_mask = _pad_mask(
            source_mask, left=expansion["left"], top=expansion["top"],
            right=expansion["right"], bottom=expansion["bottom"], fill_value=0.0,
        )
        base_expansion_mask = _pad_mask(
            torch.zeros_like(source_mask),
            left=expansion["left"], top=expansion["top"],
            right=expansion["right"], bottom=expansion["bottom"], fill_value=1.0,
        )
    base_mask = torch.maximum(base_user_mask, base_expansion_mask)
    target_w, target_h = _aligned_pad_dimension(base_w), _aligned_pad_dimension(base_h)
    if target_w > KREA_MAX_SIDE or target_h > KREA_MAX_SIDE:
        raise ValueError(
            "[Krea2 CcC Paint Prepare] Outpaint Size Error. "
            f"Required canvas: {base_w} x {base_h} px. "
            f"Aligned canvas: {target_w} x {target_h} px. "
            f"Maximum supported dimensions: {KREA_MAX_SIDE} x {KREA_MAX_SIDE} px."
        )

    pad_left, pad_right = _axis_split(target_w - base_w, "center")
    pad_top, pad_bottom = _axis_split(target_h - base_h, "center")
    padding = {"left": pad_left, "top": pad_top, "right": pad_right, "bottom": pad_bottom}
    working_image = _pad_image(base_image, base_mask, fill=padding_fill, **padding)
    working_user_mask = _pad_mask(base_user_mask, fill_value=0.0, **padding)
    working_expansion_mask = _pad_mask(base_expansion_mask, fill_value=0.0, **padding)
    working_krea_padding_mask = _pad_mask(
        torch.zeros_like(base_mask), fill_value=1.0, **padding,
    )
    working_mask = torch.maximum(working_user_mask, working_expansion_mask)
    transform = {
        "pad_left": pad_left, "pad_top": pad_top,
        "pad_right": pad_right, "pad_bottom": pad_bottom,
        **crop_transform,
    }
    context: Dict[str, Any] = {
        "mode": mode,
        "padding_fill": padding_fill,
        "source_width": source_w, "source_height": source_h,
        "base_width": base_w, "base_height": base_h,
        "target_width": target_w, "target_height": target_h,
        "source_offset_x": expansion["left"], "source_offset_y": expansion["top"],
        "outpaint_left": expansion["left"], "outpaint_top": expansion["top"],
        "outpaint_right": expansion["right"], "outpaint_bottom": expansion["bottom"],
        "transform": transform,
        "mask_bbox_size": bbox_size,
        "source_image": source,
        "base_image": base_image,
        "base_mask": base_mask,
        "base_user_mask": base_user_mask,
        "base_expansion_mask": base_expansion_mask,
        "working_image": working_image,
        "working_mask": working_mask,
        "working_user_mask": working_user_mask,
        "working_expansion_mask": working_expansion_mask,
        "working_krea_padding_mask": working_krea_padding_mask,
    }
    return context, working_image, working_mask


def restore_paint_geometry(image: torch.Tensor, paint_geometry: Dict[str, Any]) -> torch.Tensor:
    if not isinstance(paint_geometry, dict):
        raise ValueError("[Krea2 CcC Paint Restore] paint_geometry is invalid.")
    if image.ndim != 4 or image.shape[-1] < 3:
        raise ValueError("[Krea2 CcC Paint Restore] image must be [B,H,W,C].")

    mode = paint_geometry.get("mode")
    if mode not in ("pad", "crop"):
        raise ValueError(f"[Krea2 CcC Paint Restore] Unsupported geometry mode '{mode}'.")
    transform = paint_geometry["transform"]
    left, top = int(transform["pad_left"]), int(transform["pad_top"])
    base_w, base_h = int(paint_geometry["base_width"]), int(paint_geometry["base_height"])
    if image.shape[1] < top + base_h or image.shape[2] < left + base_w:
        raise ValueError("[Krea2 CcC Paint Restore] Generated image is smaller than the expected canvas.")
    generated = image[:, top:top + base_h, left:left + base_w, :3].clamp(0.0, 1.0)
    base_image = paint_geometry["base_image"].to(device=image.device, dtype=image.dtype)

    # The effective mask includes grow/feather and is stored by Paint Prepare.
    # Keep original pixels unchanged even if the VAE alters otherwise-known areas.
    mask = paint_geometry.get("restore_generated_mask")
    if mask is None:
        mask = paint_geometry["base_mask"]
    else:
        mask = mask[:, top:top + base_h, left:left + base_w]
    mask = mask.to(device=image.device, dtype=image.dtype).clamp(0.0, 1.0).unsqueeze(-1)
    composited = (generated * mask + base_image * (1.0 - mask)).clamp(0.0, 1.0)
    if mode == "pad":
        return composited

    x, y = int(transform["crop_x"]), int(transform["crop_y"])
    source = paint_geometry["source_image"].to(device=image.device, dtype=image.dtype).clone()
    source[:, y:y + base_h, x:x + base_w, :3] = composited
    return source




class CcCKrea2PaintRestore:
    """Restore Paint by removing temporary padding and composing masked crop edits."""

    CATEGORY = NODE_CATEGORY
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "restore"
    DESCRIPTION = (
        "Removes temporary Krea padding or restores the cropped image at original resolution."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"image": ("IMAGE",), "paint_geometry": ("KREA2_PAINT_GEOMETRY",)},
        }

    def restore(self, image, paint_geometry, generated_mask=None):
        # Some saved workflows still send this deleted input. The authoritative
        # compositing mask is now carried by paint_geometry from Paint Prepare.
        del generated_mask
        return (restore_paint_geometry(image, paint_geometry),)
