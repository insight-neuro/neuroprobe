"""Regression checks for Laplacian re-referencing in examples/eval_utils.py."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

from eval_utils import laplacian_rereference_neural_data  # noqa: E402

LABELS = ["X1", "A1", "A2", "A3"]  # X1 has no neighbor on its probe
VALUES = np.array([1000.0, 1.0, 10.0, 100.0])


def _data():
    return np.tile(VALUES[:, None], (1, 8))[None]


def test_default_removes_non_laplacian_and_uses_matching_electrode():
    out, labels, indices = laplacian_rereference_neural_data(_data(), LABELS)
    assert list(labels) == ["A1", "A2", "A3"]
    assert list(indices) == [1, 2, 3]
    # A1: 1 - mean(10); A2: 10 - mean(1, 100); A3: 100 - mean(10)
    np.testing.assert_allclose(out[0, :, 0], [-9.0, -40.5, 90.0])


def test_keeping_non_laplacian_matches_default_on_shared_electrodes():
    kept, labels, _ = laplacian_rereference_neural_data(
        _data(), LABELS, remove_non_laplacian=False
    )
    removed, _, _ = laplacian_rereference_neural_data(
        _data(), LABELS, remove_non_laplacian=True
    )
    assert list(labels) == LABELS
    np.testing.assert_allclose(kept[0, 1:, 0], removed[0, :, 0])
    np.testing.assert_allclose(kept[0, 0, 0], 1000.0)


@pytest.mark.parametrize("remove", [True, False])
def test_skipped_electrode_in_the_middle(remove):
    labels = ["A1", "A2", "X1", "B1", "B2"]
    values = np.array([1.0, 2.0, 500.0, 4.0, 8.0])
    data = np.tile(values[:, None], (1, 4))[None]
    out, out_labels, _ = laplacian_rereference_neural_data(
        data, labels, remove_non_laplacian=remove
    )
    result = dict(zip(out_labels, out[0, :, 0]))
    assert result["A1"] == pytest.approx(1.0 - 2.0)
    assert result["A2"] == pytest.approx(2.0 - 1.0)
    assert result["B1"] == pytest.approx(4.0 - 8.0)
    assert result["B2"] == pytest.approx(8.0 - 4.0)
    if not remove:
        assert result["X1"] == pytest.approx(500.0)
