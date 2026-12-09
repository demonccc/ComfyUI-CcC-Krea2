"""Crop an IMAGE and MASK to the mask bounding box with clamped directional margins."""

import torch

from ..constants import NODE_CATEGORY


class CcCKrea2MaskBBoxCrop:
    """Find the active mask bounds, grow them, and crop image and mask together."""

    CATEGORY = NODE_CATEGORY
    FUNCTION = "process"
    RETURN_TYPES = ("IMAGE", "MASK", "MASK", "INT", "INT", "INT", "INT")
    RETURN_NAMES = (
        "cropped_image", "cropped_mask", "bbox_mask", "x", "y", "width", "height",
    )
    DESCRIPTION = (
        "Crop image and original mask to the nonzero MASK bounding box, with "
        "independent margins clamped to image borders. bbox_mask is a full-size "
        "rectangle of the expanded crop. Empty masks select the entire image."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "mask": ("MASK",),
                "grow_left": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 1}),
                "grow_right": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 1}),
                "grow_up": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 1}),
                "grow_down": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 1}),
            }
        }

    def process(
        self, image: torch.Tensor, mask: torch.Tensor,
        grow_left: int = 0, grow_right: int = 0,
        grow_up: int = 0, grow_down: int = 0,
    ):
        if not isinstance(image, torch.Tensor) or image.ndim != 4:
            raise ValueError("[Krea2 CcC Mask BBox Crop] IMAGE must be [B,H,W,C].")
        if not isinstance(mask, torch.Tensor) or mask.ndim not in (2, 3):
            raise ValueError("[Krea2 CcC Mask BBox Crop] MASK must be [H,W] or [B,H,W].")

        batch, height, width, _ = image.shape
        if batch < 1 or height < 1 or width < 1:
            raise ValueError("[Krea2 CcC Mask BBox Crop] IMAGE must be nonempty.")
        masks = mask.unsqueeze(0) if mask.ndim == 2 else mask
        if tuple(masks.shape[1:]) != (height, width):
            raise ValueError(
                "[Krea2 CcC Mask BBox Crop] IMAGE and MASK sizes must match: "
                f"image={width}x{height}, mask={masks.shape[-1]}x{masks.shape[-2]}."
            )
        if masks.shape[0] == 1 and batch > 1:
            masks = masks.expand(batch, -1, -1)
        elif masks.shape[0] != batch:
            raise ValueError(
                "[Krea2 CcC Mask BBox Crop] MASK batch must be 1 or match IMAGE batch."
            )

        for name, value in (
            ("grow_left", grow_left), ("grow_right", grow_right),
            ("grow_up", grow_up), ("grow_down", grow_down),
        ):
            if int(value) < 0:
                raise ValueError(f"[Krea2 CcC Mask BBox Crop] {name} must be nonnegative.")

        # One common crop box for the batch keeps all outputs tensor-compatible.
        active = (masks > 0).any(dim=0)
        ys, xs = torch.where(active)
        if xs.numel():
            x0 = max(0, int(xs.min().item()) - int(grow_left))
            y0 = max(0, int(ys.min().item()) - int(grow_up))
            x1 = min(width, int(xs.max().item()) + 1 + int(grow_right))
            y1 = min(height, int(ys.max().item()) + 1 + int(grow_down))
        else:
            # An empty mask has no bounding box; preserve original dimensions.
            x0, y0, x1, y1 = 0, 0, width, height

        cropped_image = image[:, y0:y1, x0:x1, :]
        cropped_mask = masks[:, y0:y1, x0:x1]
        bbox_mask = torch.zeros(
            (batch, height, width), dtype=masks.dtype, device=masks.device,
        )
        bbox_mask[:, y0:y1, x0:x1] = 1
        return cropped_image, cropped_mask, bbox_mask, x0, y0, x1 - x0, y1 - y0
