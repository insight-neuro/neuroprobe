"""Exercise the public split functions on small, synthetic recordings."""

import os
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("ROOT_DIR_BRAINTREEBANK", "/tmp")
from neuroprobe import BrainTreebankSubject, braintreebank_subject, datasets
from neuroprobe import train_test_splits as api

HZ = api.SAMPLING_RATE
OPTIONS = dict(output_indices=True, output_dict=False)


@pytest.fixture
def subjects(tmp_path, monkeypatch):
    monkeypatch.setattr(braintreebank_subject, "ROOT_DIR", str(tmp_path))
    monkeypatch.setattr(datasets, "ROOT_DIR", str(tmp_path))
    monkeypatch.setattr(datasets, "SAVE_SUBJECT_TRIAL_DF_DIR", str(tmp_path))
    # Silence extends beyond the words, so the common cut differs from a word-only cut.
    t = np.arange(10, 199, 0.25)
    words = pd.DataFrame(
        dict(
            original_index=np.arange(len(t)),
            est_idx=t * HZ,
            face_num=np.arange(len(t)) % 3,
        )
    )
    silence = pd.DataFrame(dict(est_idx=np.arange(0, 199, 0.5) * HZ))
    result = {}
    for sid, trial in [(1, 1), (1, 2), (2, 4)]:
        key = f"btbank{sid}"
        movie = datasets.BRAINTREEBANK_SUBJECT_TRIAL_MOVIE_NAME_MAPPING[f"{key}_{trial}"]
        folder = tmp_path / "transcripts" / movie
        folder.mkdir(parents=True)
        words.to_csv(folder / "features.csv")
        for kind, frame in [("words", words), ("nonverbal", silence)]:
            frame.to_csv(tmp_path / f"subject{sid}_trial{trial}_{kind}_df.csv", index=False)
        with h5py.File(tmp_path / f"sub_{sid}_trial{trial:03}.h5", "w") as h:
            h.create_dataset("data/ch", shape=(200 * HZ,), dtype="f4")
        for tier in (
            datasets.NEUROPROBE_LITE_ELECTRODES,
            datasets.NEUROPROBE_NANO_ELECTRODES,
        ):
            monkeypatch.setitem(tier, key, ["A"])
        obj = SimpleNamespace(
            subject_id=sid,
            subject_identifier=key,
            electrode_data_length={},
            electrode_labels=["A"],
            h5_neural_data_keys={"A": "ch"},
            get_electrode_coordinates=lambda: np.zeros((1, 3)),
        )
        obj.get_trial_n_samples = BrainTreebankSubject.get_trial_n_samples.__get__(obj)
        result[sid] = obj
    return result


def windows(part):
    bounds, labels = zip(*part)
    assert len(set(np.bincount(labels))) == 1
    return np.array(bounds).T


@pytest.mark.parametrize("task", ["speech", "face_num"])
def test_shared_midpoint_and_full_support(subjects, task):
    folds = api.generate_splits_within_session(
        subjects[1], 1, task, **OPTIONS, start_neural_data_before_word_onset=HZ // 2
    )
    assert len(folds) == 2
    for i, fold in enumerate(folds):
        train, val, test = map(windows, fold.values())
        cut = (49.25 if i == 0 else 149.625) * HZ
        assert val[1].max() <= cut - HZ / 2
        assert test[0].min() >= cut + HZ / 2
        if i == 0:
            assert test[1].max() + HZ <= train[0].min()
        else:
            assert train[1].max() + HZ <= val[0].min()


@pytest.mark.parametrize("regime", ["session", "subject"])
def test_source_only_and_independent_budgets(subjects, regime):
    def split():
        if regime == "session":
            return api.generate_splits_cross_session(subjects[1], 1, "face_num", max_samples=150, **OPTIONS)[
                0
            ]
        return api.generate_splits_cross_subject(subjects, 1, 1, "face_num", max_samples=150, **OPTIONS)[0]

    fold = split()
    train, val, test = fold.values()
    assert train.dataset is val.dataset
    assert (train.dataset.subject_id, train.dataset.trial_id) == ((1, 2) if regime == "session" else (2, 4))
    assert (test.dataset.subject_id, test.dataset.trial_id) == (1, 1)
    assert [len(p) for p in fold.values()] == [150, 30, 150]
    assert [p.indices for p in fold.values()] == [p.indices for p in split().values()]
    for part, is_val in [(train, False), (val, True)]:
        start, end = windows(part)
        for left in range(16, 200, 40):
            for cut in (left, left + 8):
                assert np.all((end <= cut * HZ - HZ / 2) | (start >= cut * HZ + HZ / 2))
        assert np.all(((start // HZ % 40 >= 16) & (start // HZ % 40 < 24)) == is_val)
    start, _ = windows(test)
    assert start.min() < 50 * HZ and start.max() > 150 * HZ


def test_multiclass_and_invalid_cap(subjects):
    folds = api.generate_splits_within_session(
        subjects[1], 1, "face_num", nano=True, binary_tasks=False, **OPTIONS
    )
    for fold in folds:
        for part in fold.values():
            windows(part)
            assert {y for _, y in part} == {0, 1, 2}
    with pytest.raises(ValueError, match="No balanced split"):
        api.generate_splits_cross_session(subjects[1], 1, "face_num", max_samples=1, **OPTIONS)
