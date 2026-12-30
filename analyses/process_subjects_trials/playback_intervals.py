"""Rebuild with python -m analyses.process_subjects_trials.playback_intervals."""
from __future__ import annotations

import json
from math import ceil, floor
from pathlib import Path
from typing import List, Tuple, cast

import pandas as pd

from neuroprobe.config import (
    NEUROPROBE_FULL_SUBJECT_TRIALS,
    ROOT_DIR,
    SAVE_SUBJECT_TRIAL_DF_DIR,
)


def playback_intervals(subject: int, trial: int) -> List[Tuple[int, int]]:
    """Half-open sample intervals of continuous playback, including restarts."""
    path = Path(cast(str, ROOT_DIR)) / "subject_timings" / f"sub_{subject}_trial{trial:03d}_timings.csv"
    events = pd.read_csv(path, usecols=["type", "index"])
    intervals = []
    start = None
    for event in events[events.type != "trigger"].itertuples():
        if event.type in ("beginning", "unpause"):
            start = ceil(event.index)  # Round fractional markers inward (5/0).
        elif event.type in ("pause", "end") and start is not None:
            intervals.append((start, floor(event.index)))
            start = None
    # 1/2 and 6/4 have no end marker. Stop at the last known trigger.
    if start is not None:
        intervals.append((start, floor(events["index"].iloc[-1])))
    return intervals


if __name__ == "__main__":
    lines = [
        f'  "subject{s}_trial{t}": {json.dumps(playback_intervals(s, t))}'
        for s, t in NEUROPROBE_FULL_SUBJECT_TRIALS
    ]
    path = Path(SAVE_SUBJECT_TRIAL_DF_DIR) / "playback_intervals.json"
    path.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")
