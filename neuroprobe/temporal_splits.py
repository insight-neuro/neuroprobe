"""Shared recording-time folds; support exclusion precedes balancing and caps."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, TypedDict, cast
from numbers import Integral, Real

import numpy as np

try:
    from numpy.typing import ArrayLike, NDArray
except ImportError:  # NumPy < 1.21
    if not TYPE_CHECKING:
        ArrayLike = Any
        NDArray = np.ndarray

from .config import NEUROPROBE_GLOBAL_RANDOM_SEED


class FoldIndices(TypedDict):
    indices: Dict[str, NDArray[np.intp]]
    temporal_split: Dict[str, Any]


def temporal_fold_indices(
    start: ArrayLike,
    end: ArrayLike,
    labels: ArrayLike,
    *,
    recording_n_samples: int,
    sampling_rate: float,
    n_classes: int,
    max_samples: Optional[int] = None,
    target_only: bool = False,
    source_span: Optional[Tuple[int, int]] = None,
    label_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> List[FoldIndices]:
    """Select recording-time folds from full candidate windows expressed as raw sample indices.

    Within-session training uses the opposite half in each fold. Validation/test
    divide the held-out halves at 30% and 70% of recording time, respectively.
    ``max_samples`` is a total per-fold budget: half train, quarter validation,
    quarter test, rounded down to complete class sets. ``None`` leaves counts
    uncapped. For transfer, source_span gives the first playback start and
    last playback end. Train on the first 75% and validate on the last 25%.
    Each split has its own budget. With target_only=True, score the full target.
    Missing classes produce an empty split, without moving events
    across blocks or silently dropping fold IDs. Blocks are adjacent and half-open.
    Optional label_bounds are per-candidate (start, end) arrays in recording samples.
    """
    # numbers.Integral and Real use virtual subclasses that mypy cannot narrow.
    for name, value in (
        ("recording_n_samples", recording_n_samples),
        ("n_classes", n_classes),
    ):
        if isinstance(value, bool) or not isinstance(cast(object, value), Integral) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if max_samples is not None and (
        isinstance(max_samples, bool)
        or not isinstance(cast(object, max_samples), Integral)
        or max_samples < 1
    ):
        raise ValueError("max_samples must be a positive integer or None")
    if (
        isinstance(sampling_rate, bool)
        or not isinstance(cast(object, sampling_rate), Real)
        or not np.isfinite(sampling_rate)
        or sampling_rate <= 0
    ):
        raise ValueError("sampling_rate must be positive and finite")
    start, end, labels = np.asarray(start), np.asarray(end), np.asarray(labels)
    if start.ndim != 1 or end.shape != start.shape or labels.shape != start.shape:
        raise ValueError(
            "start, end and labels must be matching one-dimensional arrays"
        )
    if any(
        not np.issubdtype(array.dtype, np.integer) for array in (start, end, labels)
    ):
        raise TypeError(
            "start, end and labels must contain integer sample indices/classes"
        )
    if np.any(end <= start) or not np.isin(labels, np.arange(n_classes)).all():
        raise ValueError(
            "Candidate windows must be increasing and labels in [0, n_classes)"
        )
    widths = end - start
    if len(widths) and np.any(widths != widths[0]):
        raise ValueError("Candidate target windows must have one common duration")
    if not isinstance(target_only, bool):
        raise TypeError("target_only must be a bool")
    first, last = 0, recording_n_samples
    layouts: Tuple[Tuple[List[float], Tuple[str, ...]], ...]
    if source_span is not None:
        if target_only:
            raise ValueError("A transfer source cannot also be the target")
        first, last = source_span
        if not 0 <= first < last <= recording_n_samples:
            raise ValueError("Source playback span must lie within the recording")
        layouts = (([0, 0.75, 1], ("train", "val")),)
    elif target_only:
        layouts = (([0, 1], ("test",)),)
    else:
        layouts = (
            ([0, 0.3, 0.5, 1], ("val", "test", "train")),
            ([0, 0.5, 0.7, 1], ("train", "val", "test")),
        )
    result: List[FoldIndices] = []
    for fold_idx, (fractions, order) in enumerate(layouts):
        edges = first + np.ceil(np.array(fractions) * (last - first)).astype(np.int64)
        blocks, indices, eligible_counts, counts = {}, {}, {}, {}
        caps: Dict[str, Optional[int]] = dict.fromkeys(order)
        if max_samples is not None:
            # Preserve historical twofold remainder allocation and split order.
            total = (int(max_samples) // n_classes) * n_classes
            if source_span is not None:
                caps = {"train": total, "val": min(700, total)}
            elif target_only:
                caps["test"] = total
            else:
                heldout = (total + 1) // 2 if fold_idx == 0 else total // 2
                caps["train"] = total - heldout
                validation = heldout // 2
                caps["val"] = validation
                caps["test"] = heldout - validation
        for position, split in enumerate(order):
            lo, hi = int(edges[position]), int(edges[position + 1])
            if hi <= lo:
                raise ValueError("Recording too short to form distinct temporal blocks")
            blocks[split] = [lo, hi]
            keep = (start >= lo) & (end <= hi)
            if label_bounds is not None:
                label_start, label_end = label_bounds
                keep &= (label_start >= lo) & (label_end <= hi)
            by_class = [
                np.flatnonzero(keep & (labels == label)) for label in range(n_classes)
            ]
            n = min(map(len, by_class))
            cap = caps[split]
            if cap is not None:
                n = min(n, cap // n_classes)
            rng = np.random.default_rng(
                np.random.SeedSequence([NEUROPROBE_GLOBAL_RANDOM_SEED, fold_idx, position])
            )
            selected = np.concatenate(
                [rng.choice(values, n, replace=False) for values in by_class]
            )
            indices[split] = selected[np.argsort(start[selected], kind="stable")]
            eligible_counts[split] = [len(values) for values in by_class]
            counts[split] = [n] * n_classes
        result.append(
            {
                "indices": indices,
                "temporal_split": {
                    "fold_idx": fold_idx,
                    "recording_bounds_samples": [0, int(recording_n_samples)],
                    "blocks_samples": blocks,
                    "sampling_rate": float(sampling_rate),
                    # Keep default-run metadata compatible with earlier results.
                    "context_width_s": None,
                    "gap_s": 0.0,
                    "target_window_samples": int(widths[0]) if len(widths) else None,
                    "support_padding_samples": 0,
                    "balance_seed": NEUROPROBE_GLOBAL_RANDOM_SEED,
                    "max_samples": None if max_samples is None else int(max_samples),
                    "split_caps": caps,
                    "eligible_class_counts": eligible_counts,
                    "class_counts": counts,
                },
            }
        )
    return result
