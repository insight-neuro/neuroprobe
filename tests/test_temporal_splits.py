import json
import os
import runpy
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

os.environ.setdefault("ROOT_DIR_BRAINTREEBANK", "/tmp")

import neuroprobe.braintreebank_subject as subject_module
from neuroprobe import BrainTreebankSubjectTrialBenchmarkDataset, __version__
from neuroprobe.temporal_splits import temporal_fold_indices
from neuroprobe.train_test_splits import generate_splits_within_session


@pytest.mark.parametrize("width", [1, 9, 15])
def test_real_splits_containment_balancing_and_no_signal_read(subject, width):
    folds = generate_splits_within_session(
        subject,
        1,
        "speech",
        lite=False,
        output_indices=True,
        context_width_s=width,
        gap_s=1,
    )
    assert len(folds) == 2
    for fold in folds:
        meta = fold["temporal_split"]
        assert "derived_version" not in meta
        blocks = sorted(meta["blocks_samples"].values())
        assert blocks[1][0] - blocks[0][1] == 2048
        for split in ("train", "val", "test"):
            ds = fold[f"{split}_dataset"]
            assert ds.electrode_labels == ["A1", "A2"]
            bounds = [sample["data"] for sample in ds]
            labels = [sample["label"] for sample in ds]
            assert labels.count(0) == labels.count(1) > 0
            lo, hi = meta["blocks_samples"][split]
            assert all(
                a - (width - 1) * 1024 >= lo and b + (width - 1) * 1024 <= hi
                for a, b in bounds
            )
            assert all(b - a == 2048 for a, b in bounds)
    assert subject.neural_data_cache == {}
    assert subject.h5_files == {}


def test_boundaries_do_not_depend_on_task_or_seed(subject):
    speech = generate_splits_within_session(
        subject, 1, "speech", lite=False, output_indices=True, max_samples=40
    )
    volume = generate_splits_within_session(
        subject, 1, "volume", lite=False, output_indices=True
    )
    other_seed = generate_splits_within_session(
        subject,
        1,
        "speech",
        lite=False,
        output_indices=True,
        max_samples=40,
        random_seed=17,
    )
    repeat = generate_splits_within_session(
        subject, 1, "speech", lite=False, output_indices=True, max_samples=40
    )
    for a, b, c, d in zip(speech, volume, other_seed, repeat):
        assert (
            a["temporal_split"]["blocks_samples"]
            == b["temporal_split"]["blocks_samples"]
            == c["temporal_split"]["blocks_samples"]
        )
        for split, expected in (("train", 20), ("val", 10), ("test", 10)):
            assert len(a[f"{split}_dataset"]) == expected
            np.testing.assert_array_equal(
                a[f"{split}_dataset"].indices, d[f"{split}_dataset"].indices
            )
    assert not np.array_equal(
        speech[0]["train_dataset"].indices, other_seed[0]["train_dataset"].indices
    )


def test_fixed_30_70_blocks_retain_low_count_splits():
    starts = np.array([1, 2, 29, 30, 31, 49, 50, 51, 69, 70, 71, 99])
    folds = temporal_fold_indices(
        starts,
        starts + 1,
        np.arange(len(starts)) % 2,
        recording_n_samples=100,
        sampling_rate=1,
        n_classes=2,
    )
    assert [fold["temporal_split"]["blocks_samples"] for fold in folds] == [
        {"val": [0, 30], "test": [30, 50], "train": [50, 100]},
        {"train": [0, 50], "val": [50, 70], "test": [70, 100]},
    ]
    # Main's minimum-count policy belongs downstream; nonempty sparse splits
    # remain available here and complete targets may end exactly on a boundary.
    for fold in folds:
        for split, indices in fold["indices"].items():
            assert 0 < len(indices) < 20
            lo, hi = fold["temporal_split"]["blocks_samples"][split]
            assert np.all(starts[indices] >= lo)
            assert np.all(starts[indices] + 1 <= hi)


def test_late_balancing_recovers_candidates_and_supports_multiclass(subject):
    # Globally balancing before splitting would discard positive speech candidates.
    ds = BrainTreebankSubjectTrialBenchmarkDataset(
        subject,
        1,
        torch.float32,
        "speech",
        lite=False,
        output_indices=True,
        defer_selection=True,
    )
    assert len(ds) == len(ds.all_words_df) + len(ds.nonverbal_df)
    folds = generate_splits_within_session(
        subject, 1, "face_num", lite=False, binary_tasks=False, output_indices=True
    )
    for fold in folds:
        for split in ("train", "val", "test"):
            labels = [sample["label"] for sample in fold[f"{split}_dataset"]]
            assert labels.count(0) == labels.count(1) == labels.count(2) > 0


def test_actual_waveform_and_tier_electrodes(subject):
    fold = generate_splits_within_session(
        subject, 1, "speech", lite=True, nano=True, output_dict=False, max_samples=16
    )[0]
    sample, label = fold["train_dataset"][0]
    assert sample.shape == (1, 2048)
    base = fold["train_dataset"].dataset
    idx = fold["train_dataset"].indices[0]
    (start, end), expected_label = base.__getitem__(idx, force_output_indices=True)
    torch.testing.assert_close(sample[0], torch.arange(start, end, dtype=torch.float32))
    assert label == expected_label
    assert fold["train_dataset"].electrode_labels == ["A1"]


@pytest.mark.parametrize("defer_selection", [False, True])
def test_index_only_dataset_skips_waveform_cache_bounds(
    subject, monkeypatch, defer_selection
):
    def unexpected_waveform_setup(*args, **kwargs):
        raise AssertionError(
            "Index-only datasets must not prepare waveform cache bounds"
        )

    monkeypatch.setattr(
        BrainTreebankSubjectTrialBenchmarkDataset,
        "get_window_bounds",
        unexpected_waveform_setup,
    )
    monkeypatch.setattr(subject, "load_neural_data", unexpected_waveform_setup)
    dataset = BrainTreebankSubjectTrialBenchmarkDataset(
        subject,
        1,
        torch.float32,
        "speech",
        lite=False,
        output_indices=True,
        defer_selection=defer_selection,
    )
    start, end = dataset[0]["data"]
    assert end > start
    assert dataset.cache_window_from is None
    assert dataset.cache_window_to is None
    assert subject.neural_data_cache == {}
    assert subject.h5_files == {}


def test_missing_class_retains_empty_fold_metadata(subject):
    folds = generate_splits_within_session(
        subject, 1, "volume", lite=False, output_indices=True
    )
    # Monotonically increasing volume separates its low/high quartiles in time.
    assert [fold["temporal_split"]["fold_idx"] for fold in folds] == [0, 1]
    assert all(
        len(fold[f"{split}_dataset"]) == 0
        for fold in folds
        for split in ("train", "val", "test")
    )


def test_standalone_dataset_keeps_historical_interleaving(subject):
    ds = BrainTreebankSubjectTrialBenchmarkDataset(
        subject,
        1,
        torch.float32,
        "speech",
        lite=False,
        output_indices=True,
        max_samples=20,
    )
    assert [ds[i]["label"] for i in range(6)] == [1, 0, 1, 0, 1, 0]
    assert len(ds) == 20
    starts, ends, labels = ds.get_window_bounds()
    assert [(int(a), int(b)) for a, b in zip(starts, ends)] == [
        item["data"] for item in ds
    ]
    assert labels.tolist() == [item["label"] for item in ds]


@pytest.mark.parametrize(
    "options",
    [
        dict(context_width_s=0.5),
        dict(context_width_s=float("nan")),
        dict(gap_s=-1),
        dict(gap_s=100),
        dict(random_seed=True),
        dict(max_samples=0),
    ],
)
def test_invalid_temporal_parameters(options):
    with pytest.raises(ValueError):
        temporal_fold_indices(
            np.array([1, 3]),
            np.array([3, 5]),
            np.array([0, 1]),
            recording_n_samples=100,
            sampling_rate=2,
            n_classes=2,
            **options,
        )


def test_exact_boundary_and_odd_sample_gap():
    starts = np.arange(100, dtype=np.int64)
    folds = temporal_fold_indices(
        starts,
        starts + 1,
        starts % 2,
        recording_n_samples=100,
        sampling_rate=1,
        n_classes=2,
        gap_s=1,
    )
    for fold in folds:
        blocks = sorted(fold["temporal_split"]["blocks_samples"].values())
        assert blocks[1][0] - blocks[0][1] == blocks[2][0] - blocks[1][1] == 1
        for split, indices in fold["indices"].items():
            lo, hi = fold["temporal_split"]["blocks_samples"][split]
            assert np.all(starts[indices] >= lo) and np.all(starts[indices] + 1 <= hi)


def test_label_crossing_a_cut_is_excluded_only_in_that_fold():
    starts = np.array([30, 31, 32, 33, 34, 35])
    first, second = temporal_fold_indices(
        starts, starts + 1, starts % 2, recording_n_samples=100,
        sampling_rate=1, n_classes=2, label_bounds=(starts - 1, starts + 1),
    )
    # At the 30% cut the first label starts too early. The other fold has no cut there.
    assert first["temporal_split"]["eligible_class_counts"]["test"] == [2, 3]
    assert 0 not in first["indices"]["test"]
    assert 0 in second["indices"]["train"]


def test_pre_onset_window_protects_its_full_support(subject):
    folds = generate_splits_within_session(
        subject,
        1,
        "speech",
        lite=False,
        output_indices=True,
        start_neural_data_before_word_onset=1024,
        end_neural_data_after_word_onset=3072,
    )
    for fold in folds:
        assert fold["temporal_split"]["target_window_samples"] == 4096
        for split in ("train", "val", "test"):
            lo, hi = fold["temporal_split"]["blocks_samples"][split]
            assert all(
                lo <= item["data"][0] < item["data"][1] <= hi
                for item in fold[f"{split}_dataset"]
            )


def test_nano_budget_takes_precedence_over_lite(subject, monkeypatch):
    import neuroprobe.train_test_splits as split_module

    monkeypatch.setattr(split_module, "NEUROPROBE_LITE_MAX_SAMPLES", 80)
    monkeypatch.setattr(split_module, "NEUROPROBE_NANO_MAX_SAMPLES", 40)
    fold = generate_splits_within_session(
        subject, 1, "speech", lite=True, nano=True, output_indices=True
    )[0]
    assert [len(fold[f"{s}_dataset"]) for s in ("train", "val", "test")] == [20, 10, 10]


def test_odd_half_budget_keeps_historical_remainder_in_test(subject):
    folds = generate_splits_within_session(
        subject, 1, "speech", lite=False, output_indices=True, max_samples=30
    )
    for fold in folds:
        assert [len(fold[f"{s}_dataset"]) for s in ("train", "val", "test")] == [
            14,
            6,
            8,
        ]


def test_window_notch_does_not_depend_on_heldout_signal(subject, tmp_path):
    from examples.eval_utils import remove_line_noise

    fold = generate_splits_within_session(subject, 1, "speech", lite=False)[0]
    before = remove_line_noise(fold["train_dataset"][0]["data"].numpy())
    subject.clear_neural_data_cache()
    with h5py.File(tmp_path / "sub_1_trial001.h5", "r+") as handle:
        handle["data/electrode_0"][: 25 * 2048] = -1e5
    after = remove_line_noise(fold["train_dataset"][0]["data"].numpy())
    np.testing.assert_array_equal(before, after)


@pytest.mark.parametrize("sample_dtype", [np.uint32, np.uint64])
def test_unsigned_support_exclusion_matches_signed_indices(sample_dtype):
    kwargs = dict(
        recording_n_samples=100, sampling_rate=1, n_classes=2, context_width_s=15
    )
    labels = np.array([0, 1])
    signed = temporal_fold_indices(
        np.array([0, 10]), np.array([1, 11]), labels, **kwargs
    )
    unsigned = temporal_fold_indices(
        np.array([0, 10], dtype=sample_dtype),
        np.array([1, 11], dtype=sample_dtype),
        labels,
        **kwargs,
    )
    assert signed[1]["indices"]["train"].size == 0
    for left, right in zip(signed, unsigned):
        assert left["temporal_split"] == right["temporal_split"]
        for split in ("train", "val", "test"):
            np.testing.assert_array_equal(
                left["indices"][split], right["indices"][split]
            )


def test_public_temporal_generator_accepts_large_selection_seed(subject):
    seed = 2**32 + 17
    kwargs = dict(lite=False, output_indices=True, max_samples=40, random_seed=seed)
    folds = generate_splits_within_session(subject, 1, "speech", **kwargs)
    repeated = generate_splits_within_session(subject, 1, "speech", **kwargs)
    for fold, repeat in zip(folds, repeated):
        assert fold["temporal_split"]["balance_seed"] == seed
        for split in ("train", "val", "test"):
            selected = fold[f"{split}_dataset"].indices
            assert len(selected) > 0
            np.testing.assert_array_equal(selected, repeat[f"{split}_dataset"].indices)
    assert subject.neural_data_cache == {}
    assert subject.h5_files == {}


@pytest.mark.parametrize("example", ["eval_population", "eval_single_electrode"])
def test_examples_separate_unversioned_results_and_resume_matching_results(
    subject, tmp_path, monkeypatch, example
):
    examples = Path(__file__).resolve().parents[1] / "examples"
    monkeypatch.syspath_prepend(str(examples))
    monkeypatch.setattr(subject_module, "BrainTreebankSubject", lambda *a, **k: subject)
    single = example == "eval_single_electrode"
    if single:
        from sklearn.linear_model import LogisticRegression

        original_fit = LogisticRegression.fit

        def check_channel_shape(model, x, y):
            assert x.shape[1] == 2048
            return original_fit(model, x, y)

        monkeypatch.setattr(LogisticRegression, "fit", check_channel_shape)
    suffix = "_single_electrode" if single else ""
    old_directory = tmp_path / ("linear_voltage" + suffix)
    old_directory.mkdir()
    filename = f"{'electrode' if single else 'population'}_btbank1_1_speech.json"
    old_path = old_directory / filename
    old_path.write_text(
        json.dumps({"evaluation_results": {"btbank1_1": {"electrode": {"A1": {}}}}})
    )
    old_bytes = old_path.read_bytes()
    arguments = [
        example,
        "--subject_id",
        "1",
        "--trial_id",
        "1",
        "--eval_name",
        "speech,onset" if single else "speech",
        "--split_type",
        "WithinSession",
        "--only_1second",
        "--preprocess.type",
        "none",
        "--save_dir",
        str(tmp_path),
    ]
    arguments += ["--electrodes", "A1"] if single else ["--full"]
    monkeypatch.setattr(sys, "argv", arguments)
    runpy.run_path(str(examples / f"{example}.py"), run_name="__main__")

    current = list(tmp_path.glob(f"*_neuroprobe{__version__}_temporal_*{suffix}/{filename}"))
    assert len(current) == 1
    if single:
        assert (current[0].parent / "electrode_btbank1_1_onset.json").is_file()
    assert "_cuts" not in current[0].parent.name
    assert "shared-temporal" not in current[0].parent.name
    result = json.loads(current[0].read_text())["evaluation_results"]["btbank1_1"]
    scores = result["electrode"]["A1"] if single else result["population"]
    folds = scores["one_second_after_onset"]["folds"]
    assert [fold["temporal_split"]["blocks_samples"]["val"] for fold in folds] == [
        [0, 30 * 2048],
        [50 * 2048, 70 * 2048],
    ]
    assert all(np.isfinite(fold["test_roc_auc"]) for fold in folds)
    current_bytes = current[0].read_bytes()

    def unexpected_read(*args, **kwargs):
        raise AssertionError("Matching results must resume without loading waveforms")

    monkeypatch.setattr(subject, "load_neural_data", unexpected_read)
    runpy.run_path(str(examples / f"{example}.py"), run_name="__main__")
    assert current[0].read_bytes() == current_bytes
    assert old_path.read_bytes() == old_bytes
