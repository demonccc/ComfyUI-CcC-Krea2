"""Do not leave invisible Qwen image tokens in the Edit conditioning."""
import pytest
import torch

from ccc_krea2.conditioning import _excluded_edit_vision_rows


def test_hidden_vision_rows_removed_only_for_fully_invisible_merger_tokens():
    rows = _excluded_edit_vision_rows(
        vision_row_spans=[(3, 7), (10, 13)],
        merged_visibility=[
            torch.tensor([1.0, 0.0, 0.5, 0.0]),
            torch.tensor([0.0, 0.25, 1.0]),
        ],
    )
    assert rows == [4, 6, 10]
    assert 3 not in rows and 5 not in rows and 11 not in rows


def test_no_mask_does_not_remove_any_vision_token():
    assert _excluded_edit_vision_rows([(2, 4), (5, 8)], [None, None]) == []


def test_all_hidden_image_can_be_removed_entirely():
    assert _excluded_edit_vision_rows(
        [(6, 10)], [torch.zeros(4)],
    ) == [6, 7, 8, 9]


def test_qwen_grid_mismatch_does_not_silently_remove_wrong_tokens():
    with pytest.raises(ValueError, match="do not match Qwen image span"):
        _excluded_edit_vision_rows([(2, 6)], [torch.tensor([1.0, 0.0, 0.5])])


def test_multireference_count_must_match():
    with pytest.raises(ValueError, match="visibility/image span count mismatch"):
        _excluded_edit_vision_rows([(0, 2), (3, 5)], [torch.ones(2)])
