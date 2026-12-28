"""Region-aware masking at the Qwen3-VL vision encoder, not in RGB pixel space.

The original IMAGE always reaches the tokenizer. At the vision patch grid,
the visibility mask suppresses source patch features before self-attention,
keeps hard-hidden patches empty after each vision block, and scales the
main/DeepStack merger output. No colored composite enters either encoder.

The hooks are scoped to a single tokenize/encode or generate invocation.
Raise an explicit compatibility error instead of silently reverting to
a gray/RGB composite if ComfyUI changes its Qwen implementation.
"""
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
from threading import RLock

import torch
import torch.nn.functional as F


_ACTIVE = ContextVar("ccc_krea2_spatial_vision", default=None)
_INSTALLED = False
_VISUAL_LOCK = RLock()


def region_visibility_map(image, regions, global_boost=0.0):
    """General boost is the full-image first region; subsequent masks overwrite it.

    Vision visibility: -10=0%, -5=50%, 0 or positive=100%. The last
    overlapping region wins, regardless of whether its boost is positive or
    negative. The VAE/RoPE path applies the same ordering on its own scale.
    """
    def visibility_from_boost(value):
        boost = float(value)
        if not -10.0 <= boost <= 10.0:
            raise ValueError("[Krea2 CcC] Reference/mask boost must be in [-10, 10].")
        return max(0.0, min(1.0, 1.0 + boost / 10.0))

    visibility = torch.full(
        image.shape[:3], visibility_from_boost(global_boost),
        device=image.device, dtype=torch.float32,
    )
    for region in regions:
        visibility = torch.where(
            region.mask.to(device=image.device) > 0.5,
            torch.full_like(visibility, visibility_from_boost(region.boost)),
            visibility,
        )
    return visibility


def _patch_visibility(visibility, grid, device, *, conservative_halo=True):
    """Match ComfyUI's Qwen patchify order: block-row/col, then 2x2."""
    if visibility.ndim != 3 or visibility.shape[0] != 1:
        raise ValueError("[Krea2 CcC] Spatial Vision expects one-image mask batches.")
    if tuple(grid.shape) != (1, 3):
        raise ValueError("[Krea2 CcC] Unexpected Qwen image grid geometry.")
    t, h, w = (int(v) for v in grid[0].tolist())
    if t != 1 or h % 2 or w % 2:
        raise ValueError("[Krea2 CcC] Unsupported Qwen image patch grid.")
    source = visibility.float().unsqueeze(1).to(device)
    weights = F.interpolate(source, size=(h, w), mode="area")[0, 0].clamp(0.0, 1.0)
    # A 16-pixel patch can contain both visible and hidden source pixels.
    # Qwen resizes with bilinear interpolation before patchify; a hidden source
    # pixel can influence a nearby patch even when its patch-center is visible.
    # Conservatively hard-block every patch whose footprint (plus the bilinear
    # source-pixel halo) intersects a fully hidden source pixel.
    if conservative_halo:
        hidden_halo = F.max_pool2d(
            (source <= 0).float(), kernel_size=5, stride=1, padding=2
        )
        hard_footprint = F.adaptive_max_pool2d(hidden_halo, (h, w))[0, 0] > 0
        weights = weights.masked_fill(hard_footprint, 0.0)
    # The processor interleaves the patches within every 2x2 spatial group.
    grouped = weights.reshape(h // 2, 2, w // 2, 2).permute(0, 2, 1, 3)
    patches = grouped.reshape(-1)
    merged = grouped.reshape(-1, 4).mean(dim=1)
    assert patches.numel() == h * w
    return patches, merged


def _pre_patch(module, args, visibility):
    x = args[0]
    if x.shape[0] != visibility.numel():
        raise ValueError("[Krea2 CcC] Qwen patch count differs from attention mask.")
    return (x * visibility.to(device=x.device, dtype=x.dtype).unsqueeze(1),) + tuple(args[1:])


def _post_patch(module, args, output, visibility):
    return output * visibility.to(device=output.device, dtype=output.dtype).unsqueeze(1)


def _weighted_key_attention(q, k, v, num_heads, weights, original=None, **kwargs):
    """Masked Qwen self-attention: excluded patches are never eligible keys.

    Qwen calls this separately for each visual sequence. Hidden (weight 0)
    keys receive -inf in the attention logits. Partial weights use log(weight)
    as an additive prior; weight 1 is neutral. The output has the same
    [batch, tokens, heads * dim] layout as ComfyUI's optimized_attention.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise RuntimeError("[Krea2 CcC] Unexpected Qwen vision attention Q/K/V layout.")
    if q.shape[0] != 1 or k.shape[0] != 1 or q.shape[2] != k.shape[2]:
        raise RuntimeError("[Krea2 CcC] Unsupported Qwen vision attention batch/sequence.")
    if not kwargs.get("skip_reshape", False):
        raise RuntimeError("[Krea2 CcC] Qwen vision attention must use skip_reshape=True.")
    length = k.shape[2]
    if weights.numel() != length:
        raise RuntimeError("[Krea2 CcC] Spatial mask is not aligned with Qwen key sequence.")
    w = weights.to(device=q.device, dtype=torch.float32).clamp(0.0, 1.0)
    if bool(torch.all(w == 1)):
        if original is None:
            return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0).transpose(1, 2).reshape(1, length, -1)
        return original(q, k, v, num_heads, **kwargs)
    if bool(torch.all(w == 0)):
        # Every key is blocked: an all -inf mask has no valid softmax.
        return torch.zeros((1, length, q.shape[1] * q.shape[-1]), device=q.device, dtype=q.dtype)
    # Broadcastable additive log-prior over [batch, heads, query, key].
    # Hard-masked keys are -inf, never merely zero K/V vectors.
    log_prior = torch.where(w > 0, w.clamp_min(1e-30).log(), -torch.inf)
    mask = log_prior.to(dtype=q.dtype).view(1, 1, 1, length)
    attended = F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False
    )
    return attended.transpose(1, 2).reshape(1, q.shape[2], -1)


def _pre_attention(module, args, kwargs, patch_visibility):
    """Wrap the exact attention callable passed by Qwen35VisionModel.forward."""
    kwargs = dict(kwargs)
    original = kwargs.get("optimized_attention")
    if original is None:
        raise RuntimeError("[Krea2 CcC] Native Qwen vision attention callable unavailable.")
    cursor = [0]

    def masked_attention(q, k, v, num_heads, **attention_kwargs):
        length = int(k.shape[2])
        start, end = cursor[0], cursor[0] + length
        if end > patch_visibility.numel():
            raise RuntimeError("[Krea2 CcC] Qwen attention exceeds spatial mask grid.")
        cursor[0] = end
        return _weighted_key_attention(
            q, k, v, num_heads, patch_visibility[start:end],
            original=original, **attention_kwargs
        )

    kwargs["optimized_attention"] = masked_attention
    return args, kwargs


def _post_block(module, args, output, hard_visible):
    # Hard-blocked patches must not accumulate visual information from neighbors
    # across successive full-attention vision transformer layers.
    return output * hard_visible.to(device=output.device, dtype=output.dtype).unsqueeze(1)


def _post_merged(module, args, output, merged_visibility):
    if output.shape[0] != merged_visibility.numel():
        raise ValueError("[Krea2 CcC] Qwen merger output does not match mask grid.")
    return output * merged_visibility.to(device=output.device, dtype=output.dtype).unsqueeze(1)


def _post_edit_merged(module, args, output, merged_visibility):
    """Attenuate surviving Edit Vision tokens, including DeepStack features.

    Hard-hidden tokens retain their temporary features only until conditioning
    removes them. Partially visible tokens are scaled by their effective
    visibility, preventing tiny nonzero masks from yielding full-strength
    image embeddings.
    """
    if output.shape[0] != merged_visibility.numel():
        raise ValueError("[Krea2 CcC] Edit Vision merger output does not match mask grid.")
    # A zero-weight row is removed downstream; do not replace it with a
    # synthetic zero/gray feature while the encoder is still processing.
    scale = torch.where(
        merged_visibility > 0, merged_visibility, torch.ones_like(merged_visibility),
    )
    return output * scale.to(device=output.device, dtype=output.dtype).unsqueeze(1)


def _spatial_preprocess(self, embed, device):
    state = _ACTIVE.get()
    if state is None or embed.get("type") != "image":
        with _VISUAL_LOCK:
            return _ORIGINAL_PREPROCESS(self, embed, device)

    index = state["index"]
    if index >= len(state["masks"]):
        raise RuntimeError("[Krea2 CcC] More Qwen images encoded than supplied masks.")
    state["index"] += 1
    visibility = state["masks"][index]
    if visibility is None or bool(torch.all(visibility >= 1.0)):
        with _VISUAL_LOCK:
            return _ORIGINAL_PREPROCESS(self, embed, device)

    from comfy.text_encoders.qwen_vl import process_qwen2vl_images

    # This matches Qwen3VL.preprocess_embed, without replacing any RGB pixels.
    image, grid = process_qwen2vl_images(
        embed["data"], patch_size=16,
        image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5],
    )
    edit_mode = state.get("mode") == "edit"
    patches, merged = _patch_visibility(
        visibility, grid, device, conservative_halo=True
    )
    hard_visible = (patches > 0).float()
    # Edit only: a merged token represents four patches. Use their minimum
    # visibility so a nearly hidden region cannot contribute at full strength.
    edit_visibility = patches.reshape(-1, 4).amin(dim=1) if edit_mode else None
    # Hooks are attached to a shared model instance. Serialize masked encoder
    # calls so another Comfy execution cannot observe these temporary hooks.
    with _VISUAL_LOCK, ExitStack() as stack:
        handles = []
        if not edit_mode:
            # Prompt Creator's experimental feature-suppression path is unchanged.
            handles.extend([
                self.visual.patch_embed.register_forward_pre_hook(
                    lambda module, args: _pre_patch(module, args, patches)
                ),
                self.visual.patch_embed.register_forward_hook(
                    lambda module, args, out: _post_patch(module, args, out, patches)
                ),
                self.visual.merger.register_forward_hook(
                    lambda module, args, out: _post_merged(module, args, out, merged)
                ),
            ])
        for block in self.visual.blocks:
            # In Edit, remove masked keys from attention but do not generate
            # zero/neutral patch embeddings. Those can propagate as gray visual
            # features through the Qwen transformer. Fully hidden merged
            # positions are removed later from Edit's conditioning.
            handles.append(block.attn.register_forward_pre_hook(
                lambda module, args, kwargs: _pre_attention(
                    module, args, kwargs, patches
                ),
                with_kwargs=True,
            ))
            if not edit_mode:
                handles.append(block.register_forward_hook(
                    lambda module, args, out: _post_block(
                        module, args, out, hard_visible
                    )
                ))
        if not edit_mode and self.visual.deepstack_merger_list is not None:
            for merger in self.visual.deepstack_merger_list:
                handles.append(merger.register_forward_hook(
                    lambda module, args, out: _post_merged(
                        module, args, out, merged
                    )
                ))
        if edit_mode:
            # Edit already adjusts vision attention, but that alone does not
            # attenuate the magnitude of the exported image embeddings.
            # Scale both main and DeepStack output rows, leaving fully hidden
            # rows untouched until they are removed from conditioning.
            handles.append(self.visual.merger.register_forward_hook(
                lambda module, args, out: _post_edit_merged(
                    module, args, out, edit_visibility
                )
            ))
            if self.visual.deepstack_merger_list is not None:
                for merger in self.visual.deepstack_merger_list:
                    handles.append(merger.register_forward_hook(
                        lambda module, args, out: _post_edit_merged(
                            module, args, out, edit_visibility
                        )
                    ))
        for handle in handles:
            stack.callback(handle.remove)
        features, deepstack = self.visual(image.to(device, dtype=torch.float32), grid)
    state["applied"] += 1
    state["masked_patch_counts"].append(int((patches < 1).sum().item()))
    state["patch_stats"].append({
        "total": int(patches.numel()),
        "blocked": int((patches == 0).sum().item()),
        "partial": int(((patches > 0) & (patches < 1)).sum().item()),
    })
    if edit_mode:
        # A Qwen output token represents a 2x2 group of vision patches.
        # The mean visibility can be positive even when one patch is fully
        # hidden, leaking a partially obscured region into Visual mode.
        # Drop the WHOLE output token if any of its four patches is blocked.
        # Keep the Prompt Creator's spatial map and encoding unchanged.
        merged_keep = edit_visibility
        if merged_keep.numel() != merged.numel():
            raise ValueError("[Krea2 CcC] Edit Vision merged mask size mismatch.")
        state["edit_merged_visibility"][index] = merged_keep.detach().cpu()
    return features, {"grid": grid, "deepstack": deepstack}


_ORIGINAL_PREPROCESS = None


def _install():
    global _INSTALLED, _ORIGINAL_PREPROCESS
    if _INSTALLED:
        return
    try:
        from comfy.text_encoders.qwen3vl import Qwen3VL
    except ImportError as exc:
        raise RuntimeError(
            "[Krea2 CcC] Spatial Vision masks require ComfyUI's native Qwen3VL encoder."
        ) from exc
    if not hasattr(Qwen3VL, "preprocess_embed"):
        raise RuntimeError("[Krea2 CcC] Incompatible Qwen3VL.preprocess_embed API.")
    _ORIGINAL_PREPROCESS = Qwen3VL.preprocess_embed
    Qwen3VL.preprocess_embed = _spatial_preprocess
    _INSTALLED = True


@contextmanager
def spatial_vision_masks(masks, *, mode="prompt"):
    """Apply spatial masks to Qwen in isolated edit or prompt mode."""
    if mode not in ("edit", "prompt"):
        raise ValueError(f"Unsupported spatial Vision mode: {mode!r}")
    if not masks or all(v is None for v in masks):
        yield {"applied": 0, "masked_patch_counts": [], "patch_stats": [],
               "edit_merged_visibility": [None] * len(masks or [])}
        return
    if _ACTIVE.get() is not None:
        raise RuntimeError("[Krea2 CcC] Nested spatial Vision mask contexts are unsupported.")
    _install()
    state = {"masks": list(masks), "index": 0, "mode": mode,
             "applied": 0, "masked_patch_counts": [], "patch_stats": [],
             "edit_merged_visibility": [None] * len(masks)}
    token = _ACTIVE.set(state)
    try:
        yield state
        if state["index"] != len(state["masks"]):
            raise RuntimeError(
                "[Krea2 CcC] Spatial Vision masks and Qwen image count differ: "
                f"{state['index']} processed, {len(state['masks'])} supplied."
            )
        expected = sum(
            mask is not None and bool(torch.any(mask < 1.0))
            for mask in state["masks"]
        )
        if state["applied"] != expected:
            raise RuntimeError(
                "[Krea2 CcC] Spatial Vision mask was not applied to all "
                f"requested images ({state['applied']}/{expected})."
            )
    finally:
        _ACTIVE.reset(token)
