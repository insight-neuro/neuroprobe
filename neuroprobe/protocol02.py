"""Experimental one-second binary Lite manifests. No model fitting or scores."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfg
from .datasets import single_float_variables_name_remapping as scalar_columns
from .temporal_splits import temporal_fold_indices
from .timing_audit import audit_timing

HZ = cfg.SAMPLING_RATE
GUARD = HZ
HALF = GUARD // 2
CONTACTS = json.loads(Path(__file__).with_name("lite_contacts_02.json").read_text())
PROTOCOL = "0.2-lab.1"


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


@dataclass
class Events:
    start: np.ndarray
    support: np.ndarray
    values: np.ndarray

    def inside(self, lo, hi):
        return (self.support >= lo) & (self.start + HZ <= hi)


def _events(words, silence, pitch):
    """One candidate per aligned row. -1 denotes ineligible categorical rows."""
    w = words.est_idx.to_numpy(dtype=np.int64)
    s = silence.est_idx.to_numpy(dtype=np.int64)

    def word(values):
        return Events(w, w, np.asarray(values))

    tasks = {}
    for task, column in scalar_columns.items():
        values = pitch if task == "pitch" else words[column]
        tasks[task] = word(np.asarray(values, dtype=float))
    gaps = (words.start - words.end.shift()).where(
        words.sentence == words.sentence.shift()
    )
    tasks["word_gap"] = Events(
        w, np.minimum(w, np.r_[w[0], w[:-1]]), gaps.to_numpy(float)
    )
    for task, onsets in [("speech", w), ("onset", w[words.is_onset == 1])]:
        at = np.r_[onsets, s]
        tasks[task] = Events(at, at, np.repeat([1, 0], [len(onsets), len(s)]))
    tasks["face_num"] = word(
        np.select([words.face_num > 0, words.face_num == 0], [1, 0], -1)
    )
    for task, col, pos, neg in [
        ("word_index", "idx_in_sentence", 0, 1),
        ("word_head_pos", "bin_head", 0, 1),
        ("word_part_speech", "pos", "VERB", "NOUN"),
    ]:
        tasks[task] = word(
            np.select([words[col] == pos, words[col] == neg], [1, 0], -1)
        )
    if set(tasks) != set(cfg.NEUROPROBE_TASKS):
        raise ValueError("Task definitions changed")
    return tasks


@dataclass
class Recording:
    sid: int
    trial: int
    length: int
    movie: str
    tasks: dict
    provenance: dict

    @classmethod
    def load(cls, subject, trial, *, length=None):
        sid = subject.subject_id
        if (sid, trial) not in cfg.NEUROPROBE_LITE_SUBJECT_TRIALS:
            raise ValueError("0.2 lab is restricted to Lite")
        movie = cfg.BRAINTREEBANK_SUBJECT_TRIAL_MOVIE_NAME_MAPPING[
            f"btbank{sid}_{trial}"
        ]
        contacts = CONTACTS[subject.subject_identifier]
        if not set(contacts).issubset(subject.electrode_labels):
            raise ValueError("Missing contacts in fixed montage")
        root = Path(cfg.ROOT_DIR)
        prefix = Path(cfg.SAVE_SUBJECT_TRIAL_DF_DIR) / f"subject{sid}_trial{trial}"
        paths = [
            Path(str(prefix) + suffix)
            for suffix in ("_words_df.csv", "_nonverbal_df.csv")
        ]
        paths.append(
            Path(cfg.PITCH_VOLUME_FEATURES_DIR)
            / (movie + "_pitch_volume_features.json")
        )
        timing = audit_timing(
            root / "subject_timings" / f"sub_{sid}_trial{trial:03}_timings.csv"
        )
        if "rate" in timing["flags"]:
            raise ValueError("Sampling rate mismatch")
        words, silence = map(pd.read_csv, paths[:2])
        features = pd.read_csv(
            root / "transcripts" / movie / "features.csv", low_memory=False
        )
        features = features.set_index("Unnamed: 0", verify_integrity=True)
        if not words.original_index.isin(features.index).all():
            raise ValueError("Transcript indices do not cover alignment")
        cols = [
            "is_onset",
            "sentence",
            "face_num",
            "idx_in_sentence",
            "bin_head",
            "pos",
        ]
        cols += [v for k, v in scalar_columns.items() if k != "pitch"]
        words = words.join(features[cols], on="original_index")
        by_time = {
            f"{float(k):.5f}": v["enhanced_pitch"]
            for k, v in json.loads(paths[2].read_text()).items()
        }
        tasks = _events(words, silence, [by_time[f"{t:.5f}"] for t in words.start])
        if length is None:
            length = subject.get_trial_n_samples(trial)
        meta = {
            "subject": sid,
            "trial": trial,
            "length": int(length),
            "movie": movie,
            "timing": timing,
            "contacts": contacts,
            "files": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
            },
            "features": hashlib.sha256(
                words[cols].to_csv(index=False).encode()
            ).hexdigest(),
        }
        return cls(sid, trial, int(length), movie, tasks, meta)


def labels(task, events, reference, bounds):
    """Fit scalar ranks only on eligible training annotations, before capping."""
    if task not in scalar_columns and task != "word_gap":
        return events.values
    ref = reference.values[reference.inside(*bounds) & np.isfinite(reference.values)]
    if not len(ref):
        raise ValueError(f"Empty training reference for {task}")
    p = np.searchsorted(np.sort(ref), events.values, side="left") / len(ref)
    high = p >= 0.75 if task == "word_gap" else p > 0.75
    return np.where(
        np.isfinite(events.values), np.select([p < 0.25, high], [0, 1], -1), -1
    )


def shared_cut(bounds, speech, task_rows, floor=None):
    """Project the midpoint onto the feasible interval, or report infeasibility."""
    lo, hi = bounds
    times = speech.start[speech.inside(lo, hi)]
    if not len(times):
        raise ValueError("No events in held-out half")
    mid = (int(times.min()) + int(times.max()) + 1) // 2
    if floor is None:
        return mid
    if not isinstance(floor, int) or floor < 1:
        raise ValueError("Expected positive integer class floor")
    lower, upper = lo + HALF + HZ, hi - HALF - HZ
    for e, y in task_rows:
        for c in (0, 1):
            eligible = e.inside(lo, hi) & (y == c)
            if eligible.sum() < 2 * floor:
                return None
            # End of the kth earliest example and start of the kth latest support.
            lower = max(lower, int(np.sort(e.start[eligible])[floor - 1]) + HZ + HALF)
            upper = min(upper, int(np.sort(e.support[eligible])[-floor]) - HALF)
    return min(upper, max(mid, lower)) if lower <= upper else None


def within(recording, rule="midpoint", floor=50):
    n = recording.length
    mid = (n + 1) // 2
    halves = [(0, mid - HALF), (mid + HALF, n)]
    if rule not in ("fixed", "midpoint", "constrained"):
        raise ValueError("Unknown boundary rule")
    for i, held in enumerate(halves):
        rows = {
            k: (e, labels(k, e, e, halves[1 - i])) for k, e in recording.tasks.items()
        }
        cuts = [(3 * n + 9) // 10, (7 * n + 9) // 10]
        if rule != "fixed":
            cuts[i] = shared_cut(
                held,
                recording.tasks["speech"],
                rows.values(),
                floor if rule == "constrained" else None,
            )
            if cuts[i] is None:
                raise ValueError(
                    f"Infeasible shared floor for {recording.sid}/{recording.trial} fold {i}"
                )
        for task, (e, y) in rows.items():
            fold = _select(e, y, n, cuts)[i]
            yield manifest(
                recording,
                recording,
                task,
                fold,
                rule,
                floor if rule == "constrained" else None,
            )


def _select(e, y, length, cuts=None):
    valid = np.flatnonzero(y >= 0)
    order = valid[np.argsort(e.start[valid], kind="stable")]
    folds = temporal_fold_indices(
        e.start[order],
        e.start[order] + HZ,
        y[order],
        support_start=e.support[order],
        recording_n_samples=length,
        sampling_rate=HZ,
        n_classes=2,
        gap_s=1,
        heldout_cuts=cuts,
        target_only=cuts is None,
        max_samples=3500,
    )
    for f in folds:
        f["indices"] = {k: order[v] for k, v in f["indices"].items()}
    return folds


def transfer(source, target, reference="source"):
    """One source recording per comparison. Target labels never fit thresholds."""
    if reference not in ("source", "target_validation"):
        raise ValueError("Unknown transfer label reference")
    if source.movie == target.movie:
        raise ValueError("Transfer requires a different movie")
    for task, e in target.tasks.items():
        ref = source.tasks[task]
        bounds = (0, source.length)
        if reference == "source":
            y = labels(task, e, ref, bounds)
        else:
            # Benchmark construction only. No target signals or test annotations for fitting.
            y = labels(task, e, e, (0, (target.length + 1) // 2 - HALF))
        train = labels(task, ref, ref, bounds)
        (fold,) = _select(e, y, target.length)
        groups = [np.flatnonzero(ref.inside(*bounds) & (train == c)) for c in (0, 1)]
        rng = np.random.default_rng(42)
        size = min(1750, *map(len, groups))
        idx = np.concatenate([rng.choice(g, size, replace=False) for g in groups])
        fold["indices"]["train"] = idx[np.argsort(ref.start[idx], kind="stable")]
        yield manifest(source, target, task, fold, "target_half", None, reference)


def manifest(source, target, task, fold, rule, floor, reference="source"):
    meta = fold["temporal_split"]
    blocks = meta["blocks_samples"]
    train_bounds = blocks.get("train", [0, source.length])
    ref = source.tasks[task]
    partitions = {}
    for name, indices in fold["indices"].items():
        recording = source if name == "train" else target
        events = recording.tasks[task]
        if name != "train" and reference == "target_validation":
            y = labels(task, events, events, blocks["val"])
        else:
            y = labels(task, events, ref, train_bounds)
        bounds = blocks.get(name, train_bounds)
        if not events.inside(*bounds)[indices].all():
            raise ValueError("Crossing event")
        counts = np.bincount(y[indices], minlength=2)
        if counts[0] != counts[1]:
            raise ValueError("Unbalanced partition")
        partitions[name] = {
            "bounds": bounds,
            "n": len(indices),
            "events": np.column_stack((events.start[indices], y[indices])).tolist(),
        }
    result = {
        "protocol": PROTOCOL,
        "reference": reference,
        "rule": rule,
        "floor": floor,
        "task": task,
        "fold": meta["fold_idx"],
        "gap_samples": GUARD,
        "window_samples": HZ,
        "seed": 42,
        "source": source.provenance,
        "target": target.provenance,
        "partitions": partitions,
    }
    return dict(result, sha256=digest(result))
