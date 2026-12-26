import numpy as np
import pandas as pd
import pytest

from neuroprobe.audit02 import verify
from neuroprobe.protocol02 import (
    CONTACTS,
    HALF,
    HZ,
    Events,
    Recording,
    labels,
    shared_cut,
    transfer,
    within,
)
from neuroprobe.temporal_splits import temporal_fold_indices
from neuroprobe.timing_audit import audit_timing


def example(sid=1, movie="A"):
    t = np.arange(400) * HZ
    e = Events(t, t, np.arange(400) % 2)
    x = Events(t, t, np.arange(400, dtype=float) % 10)
    return Recording(
        sid,
        1,
        400 * HZ,
        movie,
        {"speech": e, "volume": x},
        {"subject": sid, "movie": movie},
    )


def test_shared_projection_and_infeasibility():
    t = np.arange(100) * HZ
    speech = Events(t, t, t)
    y = np.zeros(len(t), int)
    y[50:80] = 1
    bounds = (0, 100 * HZ)
    assert shared_cut(bounds, speech, []) == 99 * HALF
    assert shared_cut(bounds, speech, [(speech, y)], 10) == 60 * HZ + HALF
    assert shared_cut(bounds, speech, [(speech, y)], 16) is None
    with pytest.raises(ValueError, match="floor"):
        list(within(example(), "constrained", floor=500))


def test_annotation_support_cannot_cross_cut():
    starts = np.array([1, 2, 10, 11, 12, 13, 30, 31], int)
    first, _ = temporal_fold_indices(
        starts,
        starts + 1,
        np.arange(8) % 2,
        recording_n_samples=40,
        sampling_rate=1,
        n_classes=2,
        heldout_cuts=(10, 30),
        support_start=np.array([1, 2, 9, 11, 12, 13, 30, 31]),
    )
    assert first["temporal_split"]["eligible_class_counts"]["test"] == [1, 2]
    assert 2 not in first["indices"]["test"]
    with pytest.raises(ValueError, match="cut"):
        temporal_fold_indices(
            starts,
            starts + 1,
            np.arange(8) % 2,
            recording_n_samples=40,
            sampling_rate=1,
            n_classes=2,
            heldout_cuts=(20, 30),
        )


@pytest.mark.parametrize("rule", ["fixed", "midpoint", "constrained"])
def test_shared_boundaries_and_exact_assignment(rule):
    rec = example()
    rows = list(within(rec, rule, floor=5))
    assert rows == list(within(rec, rule, floor=5))
    assert len(rows) == 4
    for i in (0, 1):
        left, right = [row for row in rows if row["fold"] == i]
        for key in ("train", "val", "test"):
            assert (
                left["partitions"][key]["bounds"] == right["partitions"][key]["bounds"]
            )
            assert left["partitions"][key]["n"] >= 10
        verify(left)
        verify(right)
    rows[0]["partitions"]["test"]["events"][0][0] += 1
    with pytest.raises(ValueError, match="checksum"):
        verify(rows[0])


def test_changing_test_annotations_cannot_change_training_ranks():
    rec = example()
    e = rec.tasks["volume"]
    original = labels("volume", e, e, (0, 200 * HZ))
    e.values[200:] = -500
    altered = labels("volume", e, e, (0, 200 * HZ))
    np.testing.assert_array_equal(original[:200], altered[:200])
    assert len(set(altered[200:])) == 1


def test_transfer_reference_and_same_title_exclusion():
    source = example()
    target = example(2, "B")
    target.tasks["volume"].values += 100
    absolute = list(transfer(source, target, "source"))[1]
    relative = list(transfer(source, target, "target_validation"))[1]
    assert absolute["partitions"]["test"]["n"] == 0
    assert relative["partitions"]["test"]["n"] > 0
    assert absolute["partitions"]["train"] == relative["partitions"]["train"]
    verify(relative)
    target.tasks["volume"].values[200:] += 100
    again = list(transfer(source, target, "target_validation"))[1]
    assert again["partitions"]["val"] == relative["partitions"]["val"]
    with pytest.raises(ValueError, match="movie"):
        list(transfer(source, example(2)))


def test_timing_flags(tmp_path):
    path = tmp_path / "timings.csv"
    pd.DataFrame(
        {
            "type": ["trigger"] * 3,
            "start_time": [0, 0.125, 0.25],
            "movie_time": [0, 0.125, 0.25],
            "index": [0, 128, 256],
            "trig_type": ["est", "est", "real"],
        }
    ).to_csv(path, index=False)
    report = audit_timing(path)
    assert report["estimated"] == 2
    assert report["median_hz"] == 1024
    assert set(report["flags"]) == {"repeated_offset", "majority_estimated", "rate"}


def test_frozen_contacts():
    assert len(CONTACTS) == 6
    for channels in CONTACTS.values():
        assert len(set(channels)) == len(channels) <= 120
