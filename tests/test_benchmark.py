"""CPU-only checks using synthetic windows and packaged coordinates."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from neuroprobe import (
    BrainTreebankSubject,
    config,
    get_within_session_matched_test_sets,
    train_test_splits,
)
from neuroprobe.temporal_splits import temporal_fold_indices


def test_temporal_boundaries_and_balancing():
    start = np.arange(100)
    labels = start % 2

    def select():
        return temporal_fold_indices(
            start,
            start + 3,
            labels,
            recording_n_samples=100,
            sampling_rate=10,
            n_classes=2,
            label_bounds=(start - 2, start + 1),
            max_samples=32,
        )

    layouts = [
        {"val": (0, 30), "test": (30, 50), "train": (50, 100)},
        {"train": (0, 50), "val": (50, 70), "test": (70, 100)},
    ]
    first = select()
    assert len(first) == 2
    for fold, repeat, layout in zip(first, select(), layouts):
        for split, (lo, hi) in layout.items():
            idx = fold["indices"][split]
            np.testing.assert_array_equal(idx, repeat["indices"][split])
            assert np.all(start[idx] - 2 >= lo)
            assert np.all(start[idx] + 3 <= hi)
            count = 8 if split == "train" else 4
            assert np.bincount(labels[idx]).tolist() == [count, count]


def test_transfer_reserves_target_for_testing(monkeypatch):
    def dataset(subject, trial, **kwargs):
        starts = np.arange(100)
        return SimpleNamespace(
            subject_id=subject.subject_id,
            trial_id=trial,
            sampling_rate=10,
            playback_span=(10, 90),
            lite=kwargs["lite"],
            nano=kwargs["nano"],
            label_indices={0: starts[::2], 1: starts[1::2]},
            n_classes=2,
            brightness_radius=0,
            cache_window_to=None,
            electrode_labels=[],
            electrode_coordinates=[],
            get_window_bounds=lambda: (starts, starts + 1, starts % 2),
        )

    monkeypatch.setattr(
        train_test_splits, "BrainTreebankSubjectTrialBenchmarkDataset", dataset
    )
    subjects = {
        i: SimpleNamespace(subject_id=i, get_trial_n_samples=lambda trial: 100)
        for i in (1, 2)
    }
    (session,) = train_test_splits.generate_splits_cross_session(
        subjects[1], 1, "speech"
    )
    (subject,) = train_test_splits.generate_splits_cross_subject(
        subjects, 1, 1, "speech"
    )
    within = train_test_splits.generate_splits_within_session(subjects[1], 1, "speech")
    for fold, source in [(session, (1, 2)), (subject, (2, 0))]:
        for split, recording, bounds in [
            ("train", source, (10, 70)),
            ("val", source, (70, 90)),
            ("test", (1, 1), (0, 100)),
        ]:
            subset = fold[split + "_dataset"]
            assert (subset.dataset.subject_id, subset.dataset.trial_id) == recording
            np.testing.assert_array_equal(subset.indices, np.arange(*bounds))

        for matched, reference in zip(
            get_within_session_matched_test_sets(fold), within
        ):
            assert matched.dataset is fold["test_dataset"].dataset
            np.testing.assert_array_equal(
                matched.indices, reference["test_dataset"].indices
            )

    (capped,) = train_test_splits.generate_splits_cross_session(
        subjects[1], 1, "speech", max_samples=32
    )
    assert [len(test) for test in get_within_session_matched_test_sets(capped)] == [
        8,
        8,
    ]
    with pytest.raises(ValueError, match="cross-session"):
        get_within_session_matched_test_sets(within[0])


def test_native_clock_and_channel_order():
    assert config.get_sampling_rate(9, 0) == 1024
    assert config.get_sampling_rate(1, 1) == 2048
    subject = BrainTreebankSubject.__new__(BrainTreebankSubject)
    subject.subject_id = 1
    subject.dtype = torch.float32
    subject.electrode_labels = ["T2aA11", "T2aA12"]
    subject.electrode_ids = {"T2aA11": 0, "T2aA12": 1}
    coords = subject.get_electrode_coordinates_mni()
    np.testing.assert_allclose(
        coords,
        [[56.00070, -1.35079, -23.12667], [59.17661, -1.08893, -22.95938]],
        atol=1e-5,
    )


def test_data_path_required_only_for_access(monkeypatch, tmp_path):
    from neuroprobe import braintreebank_subject

    monkeypatch.setattr(braintreebank_subject, "ROOT_DIR", None)
    monkeypatch.delenv("ROOT_DIR_BRAINTREEBANK", raising=False)
    with pytest.raises(RuntimeError, match="ROOT_DIR_BRAINTREEBANK"):
        BrainTreebankSubject(1)

    monkeypatch.setenv("ROOT_DIR_BRAINTREEBANK", str(tmp_path))
    with pytest.raises(FileNotFoundError) as error:
        BrainTreebankSubject(1)
    assert error.value.filename == str(tmp_path / "localization/sub_1/depth-wm.csv")
