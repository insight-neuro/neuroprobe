"""Rebuild with python -m analyses.process_subjects_trials.playback_intervals."""
from pathlib import Path

import numpy as np
import pandas as pd

from neuroprobe.config import NEUROPROBE_FULL_SUBJECT_TRIALS, ROOT_DIR, SAVE_SUBJECT_TRIAL_DF_DIR


def playback_intervals(subject, trial):
    """Half-open sample intervals of continuous playback, including restarts."""
    path = Path(ROOT_DIR) / "subject_timings" / f"sub_{subject}_trial{trial:03d}_timings.csv"
    events = pd.read_csv(path, usecols=["type", "index"])
    intervals = []
    start = None
    for event in events[events.type != "trigger"].itertuples():
        if event.type in ("beginning", "unpause"):
            start = np.ceil(event.index)  # Round fractional markers inward (5/0).
        elif event.type in ("pause", "end") and start is not None:
            intervals.append((start, np.floor(event.index)))
            start = None
    # 1/2 and 6/4 have no end marker. Stop at the last known trigger.
    if start is not None:
        intervals.append((start, events["index"].iloc[-1]))
    return np.asarray(intervals, dtype=np.int64)


if __name__ == "__main__":
    intervals = {f"subject{s}_trial{t}": playback_intervals(s, t) for s, t in NEUROPROBE_FULL_SUBJECT_TRIALS}
    np.savez_compressed(Path(SAVE_SUBJECT_TRIAL_DF_DIR) / "playback_intervals.npz", **intervals)
