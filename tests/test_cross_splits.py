import numpy as np
import pytest
import torch

from neuroprobe import (
    BrainTreebankSubjectTrialBenchmarkDataset,
    generate_splits_cross_session,
    generate_splits_cross_subject,
)
from neuroprobe.temporal_splits import temporal_fold_indices


@pytest.mark.parametrize("mode", ["session", "subject"])
def test_midpoint_and_donor_selection(cross_subjects, mode):
    target = cross_subjects[1]
    options = dict(
        output_indices=True, context_width_s=9, gap_s=2, max_samples=40, random_seed=17
    )
    if mode == "session":
        (fold,) = generate_splits_cross_session(target, 1, "speech", **options)
        donor, trial = target, 2
    else:
        (fold,) = generate_splits_cross_subject(
            cross_subjects, 1, 1, "speech", **options
        )
        donor, trial = cross_subjects[2], 4

    train = fold["train_dataset"]
    reference = BrainTreebankSubjectTrialBenchmarkDataset(
        donor, trial, torch.float32, "speech", output_indices=True, max_samples=40
    )
    assert train.subject is donor and train.trial_id == trial
    assert len(train) == len(reference) == 40
    for actual, expected in zip(
        train.get_window_bounds(), reference.get_window_bounds()
    ):
        np.testing.assert_array_equal(actual, expected)

    meta = fold["temporal_split"]
    assert meta["blocks_samples"] == {
        "val": [0, 49 * 2048],
        "test": [51 * 2048, 100 * 2048],
    }
    assert meta["split_caps"] == {"val": 20, "test": 20}
    assert meta["balance_seed"] == 17
    for split in ("val", "test"):
        ds = fold[f"{split}_dataset"]
        assert ds.dataset.subject is target and ds.dataset.trial_id == 1
        assert ds.electrode_labels == ["A1", "A2"]
        assert ds.temporal_block_samples == tuple(meta["blocks_samples"][split])
        lo, hi = ds.temporal_block_samples
        assert np.bincount([item["label"] for item in ds]).tolist() == [10, 10]
        assert all(
            lo + 4 * 2048 <= a < b <= hi - 4 * 2048
            for a, b in (item["data"] for item in ds)
        )
    assert not target.neural_data_cache and not donor.neural_data_cache


def test_cross_session_alternating_partial_waveform_caches(cross_subjects):
    subject = cross_subjects[1]
    (fold,) = generate_splits_cross_session(subject, 1, "speech", max_samples=40)
    for split in ("val", "train", "test", "train", "val"):
        ds = fold[f"{split}_dataset"]
        base, index = (ds, 0) if split == "train" else (ds.dataset, ds.indices[0])
        start, end = base.__getitem__(index, force_output_indices=True)["data"]
        expected = torch.arange(start, end, dtype=torch.float32)
        torch.testing.assert_close(ds[0]["data"][0], expected)
        torch.testing.assert_close(
            subject.get_electrode_data("A1", base.trial_id, start, end), expected
        )
    subject.clear_neural_data_cache(2)
    assert set(subject.neural_data_cache) == {1}
    torch.testing.assert_close(fold["val_dataset"][0]["data"][0], expected)


def test_target_only_rounding_and_missing_class():
    starts = np.array([0, 48, 49, 50, 51, 52, 53, 100])
    params = dict(
        recording_n_samples=101, sampling_rate=1, n_classes=2, target_only=True
    )
    (fold,) = temporal_fold_indices(
        starts, starts + 1, np.array([0, 1, 1, 1, 1, 1, 0, 0]), gap_s=3, **params
    )
    assert fold["temporal_split"]["blocks_samples"] == {
        "val": [0, 50],
        "test": [53, 101],
    }
    assert fold["temporal_split"]["eligible_class_counts"] == {
        "val": [1, 2],
        "test": [2, 0],
    }
    assert fold["temporal_split"]["class_counts"] == {"val": [1, 1], "test": [0, 0]}
    assert fold["indices"]["test"].size == 0
    with pytest.raises(ValueError, match="entire temporal block"):
        temporal_fold_indices(starts, starts + 1, starts % 2, gap_s=101, **params)


def test_matching_targets_across_regimes_and_tiers(cross_subjects):
    kwargs = dict(output_indices=True, gap_s=0, max_samples=31, random_seed=2**32 + 1)
    (session,) = generate_splits_cross_session(
        cross_subjects[1], 1, "speech", include_all_other_trials=True, **kwargs
    )
    (other,) = generate_splits_cross_subject(
        cross_subjects, 1, 1, "speech", nano=True, **kwargs
    )
    assert [d.trial_id for d in session["train_dataset"].datasets] == [2]
    assert other["test_dataset"].electrode_labels == ["A1"]
    assert session["temporal_split"] == other["temporal_split"]
    for split, size in (("val", 14), ("test", 14)):
        first, second = session[f"{split}_dataset"], other[f"{split}_dataset"]
        assert len(first) == size
        np.testing.assert_array_equal(first.indices, second.indices)


def test_full_session_donors_exist():
    from neuroprobe.config import (
        NEUROPROBE_FULL_SUBJECT_TRIALS,
        NEUROPROBE_LONGEST_TRIALS_FOR_SUBJECT,
    )

    for subject, trials in NEUROPROBE_LONGEST_TRIALS_FOR_SUBJECT.items():
        assert all(
            (subject, trial) in NEUROPROBE_FULL_SUBJECT_TRIALS for trial in trials
        )


def test_cross_subject_rejects_training_subject(cross_subjects):
    with pytest.raises(ValueError, match="different donor subject"):
        generate_splits_cross_subject(cross_subjects, 2, 4, "speech")


def test_validation_filter_is_independent_of_test_signal(cross_subjects, tmp_path):
    import h5py
    from examples.eval_utils import remove_line_noise

    subject = cross_subjects[1]
    (fold,) = generate_splits_cross_session(subject, 1, "speech", gap_s=1)
    validation = fold["val_dataset"]
    before = remove_line_noise(validation[-1]["data"].numpy())
    subject.clear_neural_data_cache(1)
    test_start, _ = fold["test_dataset"].temporal_block_samples
    with h5py.File(tmp_path / "sub_1_trial001.h5", "r+") as handle:
        handle["data/electrode_0"][test_start:] = -1e5
    after = remove_line_noise(validation[-1]["data"].numpy())
    np.testing.assert_array_equal(before, after)


def test_nano_limits_donor_samples_even_with_default_lite(cross_subjects, monkeypatch):
    import neuroprobe.datasets as datasets
    from examples.eval_utils import subset_electrodes

    monkeypatch.setattr(datasets, "NEUROPROBE_NANO_MAX_SAMPLES", 40)
    donor = cross_subjects[2]
    assert subset_electrodes(donor, lite=True, nano=True) == ["A1"]
    (fold,) = generate_splits_cross_subject(
        cross_subjects, 1, 1, "speech", nano=True, output_indices=True
    )
    train = fold["train_dataset"]
    assert len(train) == 40
    assert train.electrode_labels == ["A1"]
    assert np.bincount(train.get_window_bounds()[2]).tolist() == [20, 20]
