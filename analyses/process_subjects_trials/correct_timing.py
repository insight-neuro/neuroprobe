"""Rebuild timing corrections with python -m analyses.process_subjects_trials.correct_timing."""
from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import h5py
import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d

from neuroprobe.config import (
    ROOT_DIR,
    SAMPLING_RATE,
    SAVE_SUBJECT_TRIAL_DF_DIR,
    get_sampling_rate,
)

from .process_subject_trials import obtain_nonverbal_df

# These files used elapsed recording time as movie time. Match each uninterrupted
# pulse train to the 23.976 fps schedule. Values are zero-based pulse numbers at
# each restart, verified separately against both halves of the interval pattern.
FIRST_PULSE = {(1, 2): [0, 245, 5456, 16359], (10, 1): [0, 176, 8762, 18074, 34596, 58279]}


def correct_dc4(events: pd.DataFrame, words: pd.DataFrame) -> np.ndarray:
    """Recover local trigger samples for 2/4 without changing published movie times."""
    with h5py.File(Path(cast(str, ROOT_DIR)) / "sub_2_trial004.h5", "r") as recording:
        dc = np.rint(recording["data/electrode_163"][:].ravel() / 157.2167544)  # digitizer steps
    # Weak DC4 pulses have a trough followed by a positive peak 27–41 samples later.
    rise = maximum_filter1d(dc, 15)[34:] - dc[:-34]
    peaks = np.flatnonzero((rise > 14) & (rise == maximum_filter1d(rise, 111)))
    peaks = peaks[np.diff(peaks, prepend=-100) > 45]
    if not len(peaks):
        raise ValueError("No DC4 pulses found for 2/4")

    triggers = events[events.type == "trigger"]
    samples = triggers["index"].to_numpy()
    corrected = samples.copy()
    runs = np.split(np.arange(len(samples)), np.flatnonzero(np.diff(samples) > SAMPLING_RATE) + 1)
    for run in runs:
        for block in np.array_split(run, max(1, len(run) // 100)):
            # Estimate the dominant local delay from nearby pulses in this playback run.
            x = samples[block]
            neighbors = np.searchsorted(peaks, x)[:, None] + np.arange(-2, 2)
            offsets = peaks.take(neighbors, mode="clip") - x[:, None]
            counts, _ = np.histogram(offsets, bins=np.arange(-165, 167) - 0.5)
            delay = np.convolve(counts, np.ones(13), mode="same").argmax() - 165
            best = np.abs(offsets - delay).argmin(axis=1)
            shift = offsets[np.arange(len(x)), best]
            corrected[block] += np.where(np.abs(shift - delay) <= 8, shift, 0)

    if np.any(np.diff(corrected) <= 0):
        raise ValueError("Non-monotonic DC4 anchors for 2/4")
    movie = triggers.movie_time.to_numpy()
    time = words[["start", "end"]].to_numpy()
    i = np.searchsorted(movie, time).clip(max=len(movie) - 1)
    valid = np.abs(movie[i] - time) < 0.25
    for marker in events.loc[events.type != "trigger", "movie_time"]:
        valid &= np.abs(time - marker) > 2
    # Preserve original bounds for unmatched anchors and near playback interruptions.
    return words[["est_idx", "est_end_idx"]].to_numpy() + np.where(valid, corrected[i] - samples[i], 0)


def corrected_bounds(subject: int, trial: int, words: pd.DataFrame) -> np.ndarray:
    path = Path(cast(str, ROOT_DIR)) / "subject_timings" / f"sub_{subject}_trial{trial:03d}_timings.csv"
    events = pd.read_csv(path)
    if (subject, trial) == (2, 4):
        return correct_dc4(events, words)
    if (subject, trial) == (9, 0):
        triggers = events[events.type == "trigger"]
        movie = triggers.movie_time.to_numpy()
        time = words[["start", "end"]].to_numpy()
        i = np.searchsorted(movie, time)
        return triggers["index"].to_numpy()[i] + np.rint((time - movie[i]) * get_sampling_rate(subject, trial)).astype(int)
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
    arrays: dict[str, Any] = {}
    for subject, trial in [*FIRST_PULSE, (2, 4), (9, 0)]:
        key = f"subject{subject}_trial{trial}"
        words = pd.read_csv(folder / f"{key}_words_df.csv")
        bounds = corrected_bounds(subject, trial, words)
        words[["est_idx", "est_end_idx"]] = bounds
        silence = obtain_nonverbal_df(subject, trial, words)
        arrays[key] = bounds.astype(np.int32)
        arrays[key + "_nonverbal"] = silence.to_records(index=False)
    np.savez_compressed(folder / "corrected_timing.npz", **arrays)
