"""Qwen3-VL text/vision conditioning builder for positive and negative prompts."""

import torch
from dataclasses import dataclass, field
from typing import List, Tuple, Any, Dict
from .constants import LOGGER_PREFIX
from .vision_prep import resolve_qwen_encoder_config, calculate_native_qwen_geometry
from .vision_spatial_mask import spatial_vision_masks


@dataclass
class EncodedQwenContext:
    tokens: Any
    conditioning: List[Any]
    physical_images: List[Any]
    physical_image_map: List[Dict[str, Any]]
    vision_row_spans: List[Tuple[int, int]]
    warnings: List[str]
    pos_rows_before: int = 0
    pos_rows_after: int = 0
    neg_rows: int = 0
    token_stream_key: str = "qwen3vl"
    template_prefix_rows_removed: int = 0
    removed_row_indices: List[int] = field(default_factory=list)
    masked_vision_rows_removed: int = 0
    masked_vision_patches_blocked: int = 0
    masked_vision_patches_partial: int = 0


try:
    from comfy.text_encoders.krea2 import KREA2_TEMPLATE
except ImportError:
    KREA2_TEMPLATE = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"


# Upstream comfyui-krea2edit / Krea2EditGroundedEncode training-matched
# system instruction. The generic Krea2 template is not equivalent for Edit.
KREA2_EDIT_GROUNDED_TEMPLATE = (
    "<|im_start|>system\\n"
    "Describe the image by detailing the color, shape, size, "
    "texture, quantity, text, spatial relationships of the objects and background:"
    "<|im_end|>\\n<|im_start|>user\\n{}<|im_end|>\\n<|im_start|>assistant\\n"
)


def attach_reference_latents_to_conditioning(
    conditioning: List[Any], reference_latents: List[torch.Tensor]
) -> List[Any]:
    """Attach standard ComfyUI reference_latents metadata to conditioning list with append semantics."""
    if not conditioning or not reference_latents:
        return conditioning

    try:
        import node_helpers

        return node_helpers.conditioning_set_values(conditioning, {"reference_latents": reference_latents}, append=True)
    except (ImportError, AttributeError):
        # Fallback for isolated environments without node_helpers
        updated_cond = []
        for cond_tuple in conditioning:
            if isinstance(cond_tuple, (list, tuple)) and len(cond_tuple) >= 2:
                t, d = cond_tuple[0], dict(cond_tuple[1])
                existing_refs = d.get("reference_latents", [])
                if isinstance(existing_refs, (list, tuple)):
                    d["reference_latents"] = list(existing_refs) + list(reference_latents)
                else:
                    d["reference_latents"] = list(reference_latents)
                updated_cond.append((t, d))
            else:
                updated_cond.append(cond_tuple)
        return updated_cond


def resolve_qwen_token_stream(tokens: Any, allow_raw_list_test_helper: bool = False) -> Tuple[List[Any], str]:
    """Explicitly resolve supported token stream from CLIP tokens dictionary."""
    if isinstance(tokens, list):
        if allow_raw_list_test_helper:
            return tokens, "raw_list"
        raise ValueError(
            f"{LOGGER_PREFIX} Raw list token stream is permitted only as an internal test helper, "
            f"not as a production token stream. Got raw list."
        )

    if not isinstance(tokens, dict):
        raise ValueError(f"{LOGGER_PREFIX} Tokens must be a dict or list, got {type(tokens).__name__}.")

    attempted_keys = ["qwen3vl_4b", "qwen_vl", "qwen3vl"]
    rejection_reasons = {}

    for k in attempted_keys:
        if k not in tokens:
            rejection_reasons[k] = "key not present in tokens dict"
            continue
        val = tokens[k]
        if not val:
            rejection_reasons[k] = "key present but value is empty or None"
            continue
        if isinstance(val, list):
            pairs = val[0] if len(val) > 0 and isinstance(val[0], list) else val
            if isinstance(pairs, list):
                return pairs, k
            else:
                rejection_reasons[k] = f"invalid token pair sequence type: {type(pairs).__name__}"
        else:
            rejection_reasons[k] = f"invalid value type: {type(val).__name__}"

    available_keys = list(tokens.keys())
    reason_str = "; ".join(f"'{k}': {r}" for k, r in rejection_reasons.items())
    raise ValueError(
        f"{LOGGER_PREFIX} Incompatible CLIP token structure. "
        f"Available token keys: {available_keys}. "
        f"Recognized keys attempted: {attempted_keys}. "
        f"Rejection details: {reason_str}"
    )


def calculate_qwen_rows_from_embedded_image(elem: Dict[str, Any], clip: Any, test_mode: bool = False) -> int:
    """Calculate Qwen visual output rows directly from embedded token dict 'data' tensor."""
    if "data" not in elem:
        raise ValueError(f"{LOGGER_PREFIX} Embedded token dictionary missing required 'data' image key.")

    image_data = elem["data"]
    if not isinstance(image_data, torch.Tensor):
        raise ValueError(
            f"{LOGGER_PREFIX} Embedded image 'data' must be a torch.Tensor, "
            f"got {type(image_data).__name__}."
        )

    config = resolve_qwen_encoder_config(clip)

    try:
        from comfy.text_encoders.qwen_vl import process_qwen2vl_images

        _, image_grid_thw = process_qwen2vl_images(
            image_data,
            min_pixels=config.min_pixels,
            max_pixels=config.max_pixels,
            patch_size=config.patch_size,
        )
    except ImportError as err:
        import sys

        is_isolated_test = test_mode or (
            "comfy" not in sys.modules and "comfy.text_encoders.qwen_vl" not in sys.modules
        )
        if is_isolated_test:
            if image_data.ndim == 4:
                if image_data.shape[1] in (1, 3, 4):
                    ih, iw = image_data.shape[2], image_data.shape[3]
                else:
                    ih, iw = image_data.shape[1], image_data.shape[2]
            elif image_data.ndim == 3:
                if image_data.shape[0] in (1, 3, 4):
                    ih, iw = image_data.shape[1], image_data.shape[2]
                else:
                    ih, iw = image_data.shape[0], image_data.shape[1]
            else:
                raise ValueError(
                    f"{LOGGER_PREFIX} Unsupported embedded image 'data' tensor shape: {image_data.shape}."
                ) from err

            native_h, native_w = calculate_native_qwen_geometry(ih, iw, config)
            grid_h = native_h // config.patch_size
            grid_w = native_w // config.patch_size
            image_grid_thw = torch.tensor([[1, grid_h, grid_w]], dtype=torch.int64)
        else:
            raise RuntimeError(
                f"{LOGGER_PREFIX} Required Qwen processor 'comfy.text_encoders.qwen_vl.process_qwen2vl_images' unavailable (ImportError: {err})."
            ) from err
    except Exception as err:
        import sys

        is_isolated_test = test_mode or (
            "comfy" not in sys.modules and "comfy.text_encoders.qwen_vl" not in sys.modules
        )
        if is_isolated_test:
            if image_data.ndim == 4:
                if image_data.shape[1] in (1, 3, 4):
                    ih, iw = image_data.shape[2], image_data.shape[3]
                else:
                    ih, iw = image_data.shape[1], image_data.shape[2]
            elif image_data.ndim == 3:
                if image_data.shape[0] in (1, 3, 4):
                    ih, iw = image_data.shape[1], image_data.shape[2]
                else:
                    ih, iw = image_data.shape[0], image_data.shape[1]
            else:
                raise ValueError(
                    f"{LOGGER_PREFIX} Unsupported embedded image 'data' tensor shape: {image_data.shape}."
                ) from err

            native_h, native_w = calculate_native_qwen_geometry(ih, iw, config)
            grid_h = native_h // config.patch_size
            grid_w = native_w // config.patch_size
            image_grid_thw = torch.tensor([[1, grid_h, grid_w]], dtype=torch.int64)
        else:
            raise RuntimeError(f"{LOGGER_PREFIX} Qwen visual processor failed ({type(err).__name__}: {err}).") from err

    merge_sq = config.merge_size * config.merge_size
    total_rows = 0
    for grid in image_grid_thw:
        t, h, w = int(grid[0]), int(grid[1]), int(grid[2])
        total_rows += (t * h * w) // merge_sq

    return max(1, total_rows)


def extract_vision_spans_from_tokens(
    tokens: Any,
    physical_image_map: List[Dict[str, Any]],
    clip: Any = None,
    allow_raw_list_test_helper: bool = False,
    test_mode: bool = False,
) -> Tuple[List[Tuple[int, int]], List[str], str, int]:
    """Extract vision row spans from Qwen token stream using real Qwen grid geometry after template prefix stripping."""
    warnings: List[str] = []

    if not tokens and not physical_image_map:
        return [], warnings, "none", 0

    tok_pairs, stream_key = resolve_qwen_token_stream(tokens, allow_raw_list_test_helper=allow_raw_list_test_helper)

    IM_START = 151644
    USER = 872
    NEWLINE = 198

    spans = []
    rows_counter = 0
    template_end = -1
    count_im_start = 0
    ids = []
    img_idx = 0

    for v in tok_pairs:
        elem = v[0] if isinstance(v, (list, tuple)) else v
        if isinstance(elem, dict):
            n = calculate_qwen_rows_from_embedded_image(elem, clip, test_mode=test_mode)
            spans.append((rows_counter, rows_counter + n))
            ids.append(None)
            rows_counter += n
            img_idx += 1
        else:
            try:
                tid = int(elem) if not torch.is_tensor(elem) else -1
            except (ValueError, TypeError):
                tid = -1
            if tid == IM_START and count_im_start < 2:
                template_end = rows_counter
                count_im_start += 1
            ids.append(tid)
            rows_counter += 1

    if template_end >= 0 and len(ids) > (template_end + 3):
        if ids[template_end + 1] == USER and ids[template_end + 2] == NEWLINE:
            template_end += 3

    template_end = max(template_end, 0)
    adjusted_spans = [(max(s - template_end, 0), e - template_end) for s, e in spans if e > template_end]

    if physical_image_map:
        if len(adjusted_spans) != len(physical_image_map):
            raise ValueError(
                f"{LOGGER_PREFIX} Vision span validation failed: extracted spans count ({len(adjusted_spans)}) "
                f"does not match physical Qwen images count ({len(physical_image_map)})."
            )

        for i, (s, e) in enumerate(adjusted_spans):
            if e <= s:
                raise ValueError(
                    f"{LOGGER_PREFIX} Vision span validation failed: span {i} has non-positive length ({s}, {e})."
                )
            if s < 0:
                raise ValueError(
                    f"{LOGGER_PREFIX} Vision span validation failed: span {i} start index is negative ({s})."
                )

        for i in range(len(adjusted_spans) - 1):
            s1, e1 = adjusted_spans[i]
            s2, e2 = adjusted_spans[i + 1]
            if s2 < e1:
                raise ValueError(
                    f"{LOGGER_PREFIX} Vision span validation failed: overlapping or out-of-order spans detected "
                    f"at index {i} ({s1}, {e1}) and {i + 1} ({s2}, {e2})."
                )

    return adjusted_spans, warnings, stream_key, template_end


def apply_vision_weights_to_conditioning(
    conditioning: List[Any],
    physical_image_map: List[Dict[str, Any]],
    vision_row_spans: List[Tuple[int, int]],
    removed_row_indices: List[int] = None,
) -> List[Any]:
    """Scale only image-token rows, never prompt text or reference annotations.

    Operate after Semantic rows are removed so 0.0 always leaves that
    image's surviving Qwen rows zero. Keep negative and positive branches
    consistent; a neutral weight is an exact no-op.
    """
    if len(physical_image_map) != len(vision_row_spans):
        raise ValueError("[Krea2 CcC] Vision weight requires aligned image spans.")
    operations = []
    for (start, end), item in zip(vision_row_spans, physical_image_map):
        weight = float(getattr(item.get("spec"), "vision_weight", 1.0))
        if not 0.0 <= weight <= 2.0:
            raise ValueError("[Krea2 CcC] vision_weight must be in [0, 2].")
        if weight != 1.0:
            operations.append((start, end, weight))
    if not operations or not conditioning:
        return conditioning

    removed = sorted(removed_row_indices or [])
    removed_set = set(removed)
    result = []
    for cond_entry in conditioning:
        if not isinstance(cond_entry, (list, tuple)) or not isinstance(cond_entry[0], torch.Tensor):
            result.append(cond_entry)
            continue
        tensor = cond_entry[0].clone()
        for start, end, weight in operations:
            # Semantic processing can remove image rows; map source indices to
            # the surviving sequence rather than assuming unchanged positions.
            indices = [
                i - sum(1 for removed_idx in removed if removed_idx < i)
                for i in range(start, end) if i not in removed_set
            ]
            if indices:
                if max(indices) >= tensor.shape[1]:
                    raise ValueError("[Krea2 CcC] Vision weight span exceeds conditioning rows.")
                tensor[:, indices, :] *= weight
        result.append([tensor, cond_entry[1] if len(cond_entry) > 1 else {}])
    return result


def _excluded_edit_vision_rows(
    vision_row_spans: List[Tuple[int, int]],
    merged_visibility: List[Any],
) -> List[int]:
    """Select fully invisible Qwen image tokens for removal from Edit context.

    The Qwen vision merger emits one token per 2x2 group of image patches.
    Leaving those tokens in conditioning with zeroed visual features may
    introduce a neutral/gray-looking patch in the generated scene. Drop them
    entirely; partially visible tokens are retained.
    """
    if len(merged_visibility) != len(vision_row_spans):
        raise ValueError(f"{LOGGER_PREFIX} Edit Vision visibility/image span count mismatch.")
    excluded = []
    for (start, end), weight in zip(vision_row_spans, merged_visibility):
        if weight is None:
            continue
        values = weight.detach().flatten()
        if values.numel() != end - start:
            raise ValueError(
                f"{LOGGER_PREFIX} Edit Vision masked merger tokens ({values.numel()}) "
                f"do not match Qwen image span ({end-start})."
            )
        excluded.extend(start + i for i in torch.nonzero(values <= 0.0).flatten().tolist())
    return excluded


def encode_krea2_qwen_context(
    clip: Any,
    prompt: str,
    physical_images: List[Any],
    physical_image_map: List[Dict[str, Any]],
    is_positive: bool = True,
    allow_raw_list_test_helper: bool = False,
    test_mode: bool = False,
) -> EncodedQwenContext:
    """Tokenize and encode prompt with Qwen, returning EncodedQwenContext with span metadata."""
    if clip is None:
        raise ValueError(f"{LOGGER_PREFIX} CLIP text encoder input cannot be None.")

    warnings_list: List[str] = []
    try:
        tokens = clip.tokenize(
            prompt or "", images=physical_images,
            llama_template=KREA2_EDIT_GROUNDED_TEMPLATE,
        )
    except TypeError as e:
        raise TypeError(
            f"{LOGGER_PREFIX} Qwen encoder does not accept llama_template; "
            "Krea2Edit's grounded system instruction cannot be guaranteed. "
            "Use a compatible Qwen3-VL encoder."
        ) from e
    except Exception as e:
        raise ValueError(f"{LOGGER_PREFIX} Failed to tokenize prompt with Qwen CLIP text encoder: {e}") from e

    # Edit uses the ORIGINAL spatial patch visibility path (from 7e7ea10),
    # never the experimental Prompt Creator key-attention hooks.
    visibility_maps = [item.get("vision_visibility_map") for item in physical_image_map]
    with spatial_vision_masks(visibility_maps, mode="edit") as spatial_stats:
        conditioning = clip.encode_from_tokens_scheduled(tokens)

    is_test_env = test_mode or getattr(clip, "is_test_dummy", False) or type(clip).__name__.startswith("Dummy")

    vision_row_spans, span_warnings, stream_key, template_end = extract_vision_spans_from_tokens(
        tokens=tokens,
        physical_image_map=physical_image_map,
        clip=clip,
        allow_raw_list_test_helper=allow_raw_list_test_helper,
        test_mode=is_test_env,
    )
    warnings_list.extend(span_warnings)

    pos_rows_before = 0
    pos_rows_after = 0
    removed_row_indices: List[int] = []

    if conditioning and isinstance(conditioning, list) and len(conditioning) > 0:
        c_tensor = conditioning[0][0] if isinstance(conditioning[0], (list, tuple)) else None
        if isinstance(c_tensor, torch.Tensor):
            pos_rows_before = c_tensor.shape[1]
            pos_rows_after = pos_rows_before

            for idx, (s_start, s_end) in enumerate(vision_row_spans):
                if s_end > pos_rows_before:
                    raise ValueError(
                        f"{LOGGER_PREFIX} Vision span validation failed: span {idx} end index ({s_end}) "
                        f"exceeds encoded conditioning sequence length ({pos_rows_before})."
                    )

    # Exclude completely masked image tokens from Edit, instead of leaving
    # zeroed/neutral placeholders that can show up as gray regions.
    # Semantic still removes all its image rows, by design.
    blocked_edit_rows = _excluded_edit_vision_rows(
        vision_row_spans, spatial_stats["edit_merged_visibility"]
    )
    if blocked_edit_rows:
        warnings_list.append(
            f"Edit Vision masked tokens removed from conditioning: {len(blocked_edit_rows)}."
        )

    # Encode both modes with exactly the same multimodal Qwen input.
    # Semantic removes all image rows and Visual removes only fully hidden rows.
    # Text rows (including the user's prompt and optional instruction) are
    # preserved after Qwen has processed the image. No text generation occurs.
    if conditioning and physical_image_map:
        semantic_indices = list(blocked_edit_rows)
        for (start, end), item in zip(vision_row_spans, physical_image_map):
            spec = item.get("spec")
            mode = str(getattr(spec, "vision_reference_mode", "visual") or "visual")
            if mode == "semantic":
                semantic_indices.extend(range(start, end))
            elif mode not in ("visual", ""):
                raise ValueError(f"[Krea2 CcC] Unsupported Vision mode: {mode!r}.")
        if semantic_indices:
            removed_row_indices = sorted(set(semantic_indices))
            new_conditioning = []
            for cond_entry in conditioning:
                if not isinstance(cond_entry, (list, tuple)) or not isinstance(cond_entry[0], torch.Tensor):
                    new_conditioning.append(cond_entry)
                    continue
                tensor = cond_entry[0]
                keep = torch.ones(tensor.shape[1], dtype=torch.bool, device=tensor.device)
                keep[removed_row_indices] = False
                extras = dict(cond_entry[1]) if len(cond_entry) > 1 and isinstance(cond_entry[1], dict) else {}
                mask = extras.get("attention_mask")
                if isinstance(mask, torch.Tensor) and mask.shape[-1] == tensor.shape[1]:
                    extras["attention_mask"] = mask[..., keep.to(mask.device)]
                else:
                    extras.pop("attention_mask", None)
                new_conditioning.append([tensor[:, keep, :], extras])
                pos_rows_after = int(keep.sum().item())
            conditioning = new_conditioning

    # Qwen Vision Weight belongs only to the image token spans and is applied
    # after any per-mode Vision transform, never to text or VAE/RoPE latents.
    conditioning = apply_vision_weights_to_conditioning(
        conditioning, physical_image_map, vision_row_spans, removed_row_indices
    )

    neg_rows = 0
    if not is_positive and conditioning and isinstance(conditioning, list) and len(conditioning) > 0:
        c_tensor = conditioning[0][0] if isinstance(conditioning[0], (list, tuple)) else None
        if isinstance(c_tensor, torch.Tensor):
            neg_rows = c_tensor.shape[1]

    return EncodedQwenContext(
        tokens=tokens,
        conditioning=conditioning,
        physical_images=physical_images,
        physical_image_map=physical_image_map,
        vision_row_spans=vision_row_spans,
        warnings=warnings_list,
        pos_rows_before=pos_rows_before,
        pos_rows_after=pos_rows_after,
        neg_rows=neg_rows,
        token_stream_key=stream_key,
        template_prefix_rows_removed=template_end,
        removed_row_indices=removed_row_indices,
        masked_vision_rows_removed=len(blocked_edit_rows),
        masked_vision_patches_blocked=sum(
            stat["blocked"] for stat in spatial_stats["patch_stats"]
        ),
        masked_vision_patches_partial=sum(
            stat["partial"] for stat in spatial_stats["patch_stats"]
        ),
    )


