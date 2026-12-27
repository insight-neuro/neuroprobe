"""Rebuild timing corrections with python -m analyses.process_subjects_trials.correct_timing."""
from pathlib import Path

import numpy as np
import pandas as pd

from neuroprobe.config import ROOT_DIR, SAMPLING_RATE, SAVE_SUBJECT_TRIAL_DF_DIR
from .process_subject_trials import obtain_nonverbal_df


# These files used elapsed recording time as movie time. Match each uninterrupted
# pulse train to the 23.976 fps schedule. Values are zero-based pulse numbers at
# each restart, verified separately against both halves of the interval pattern.
FIRST_PULSE = {(1, 2): [0, 245, 5456, 16359], (10, 1): [0, 176, 8762, 18074, 34596, 58279]}


def corrected_bounds(subject, trial, words):
    path = Path(ROOT_DIR) / "subject_timings" / f"sub_{subject}_trial{trial:03d}_timings.csv"
    events = pd.read_csv(path)
    samples = events.loc[events.type == "trigger", "index"].to_numpy()
    runs = np.split(samples, np.flatnonzero(np.diff(samples) > SAMPLING_RATE) + 1)
    # The final seven pulses on 10/1 follow all words and cannot establish phase.
    if (subject, trial) == (10, 1) and len(runs[-1]) == 7:
        runs.pop()
    first = FIRST_PULSE[subject, trial]
    if len(runs) != len(first):
        raise ValueError(f"Unexpected playback segments in {path}")
    pulse = np.concatenate([start + np.arange(len(run)) for start, run in zip(first, runs)])
    # Every 125 s the 10 Hz tick at 62.5 s falls exactly between frames and is absent.
    tick = pulse + 1 + (pulse + 625) // 1249
    movie = np.rint(tick * 23.976 / 10) / 23.976
    time = words[["start", "end"]].to_numpy()
    i = np.searchsorted(movie, time)
    if np.any((i == 0) | (i >= len(movie))) or np.any(samples[i] - samples[i - 1] >= SAMPLING_RATE):
        raise ValueError(f"Word boundary outside continuous playback in {path}")
    return samples[i] + np.rint((time - movie[i]) * SAMPLING_RATE).astype(int)


if __name__ == "__main__":
    folder = Path(SAVE_SUBJECT_TRIAL_DF_DIR)
    arrays = {}
    for subject, trial in FIRST_PULSE:
        key = f"subject{subject}_trial{trial}"
        words = pd.read_csv(folder / f"{key}_words_df.csv")
        bounds = corrected_bounds(subject, trial, words)
        words[["est_idx", "est_end_idx"]] = bounds
        silence = obtain_nonverbal_df(subject, trial, words)
        arrays[key] = bounds.astype(np.int32)
        arrays[key + "_nonverbal"] = silence.to_records(index=False)
    np.savez_compressed(folder / "corrected_timing.npz", **arrays)
