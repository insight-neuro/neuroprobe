"""Regenerate the frozen Lite and Nano lists with python -m analyses.select_anatomical_electrodes."""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from functools import lru_cache
from typing import List, Mapping, Sequence

from neuroprobe import BrainTreebankSubject, config


def contiguous_runs(labels: Sequence[str]) -> List[List[str]]:
    contacts = []
    for label in labels:
        match = re.fullmatch(r"(.+?)(\d+)", label)
        assert match is not None
        shaft, number = match.groups()
        contacts.append((shaft, int(number), label))

    runs: List[List[str]] = []
    previous = None
    for shaft, number, label in sorted(contacts):
        if previous != (shaft, number - 1):
            runs.append([])
        runs[-1].append(label)
        previous = (shaft, number)
    return [run for run in runs if len(run) >= 2]


def select(runs: List[List[str]], regions: Mapping[str, str], cap: int, seed: str) -> List[List[str]]:
    @lru_cache(None)
    def ways(i: int, n: int) -> int:
        """Count subsets of runs[i:] containing exactly n contacts."""
        if n < 0:
            return 0
        if i == len(runs):
            return int(n == 0)
        return ways(i + 1, n) + ways(i + 1, n - len(runs[i]))

    size = max(n for n in range(cap + 1) if ways(0, n))
    pool = Counter(regions[label] for run in runs for label in run)
    total = sum(pool.values())

    def draw(i: int) -> List[List[str]]:
        # Each maximal-size subset has one rank. Skip entire groups of subsets at a time.
        rank = random.Random(f"{seed}/{i}").randrange(ways(0, size))
        remaining = size
        chosen = []
        for j, run in enumerate(runs):
            skip = ways(j + 1, remaining)
            if rank >= skip:
                chosen.append(run)
                remaining -= len(run)
                rank -= skip
        return chosen

    def distance(subset: List[List[str]]) -> int:
        # L1 distance between regional proportions, scaled to keep ties exact.
        counts = Counter(regions[label] for run in subset for label in run)
        return sum(abs(counts[r] * total - pool[r] * size) for r in pool)

    return min((draw(i) for i in range(256)), key=distance)


if __name__ == "__main__":
    lite, nano = {}, {}
    for sid in sorted({s for s, _ in config.NEUROPROBE_FULL_SUBJECT_TRIALS}):
        subject = BrainTreebankSubject(sid)
        regions = subject.localization_data.set_index("Electrode")["DesikanKilliany"].to_dict()
        seed = f"neuroprobe/{config.NEUROPROBE_GLOBAL_RANDOM_SEED}/{sid}"
        runs = contiguous_runs(subject.electrode_labels)
        large = select(runs, regions, 120, f"{seed}/lite")
        small = select(large, regions, 30, f"{seed}/nano")
        lite[subject.subject_identifier] = [label for run in large for label in run]
        nano[subject.subject_identifier] = [label for run in small for label in run]
    print("NEUROPROBE_LITE_ELECTRODES =", json.dumps(lite))
    print("NEUROPROBE_NANO_ELECTRODES =", json.dumps(nano))
