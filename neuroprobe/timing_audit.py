"""Inspect release clocks independently of model scores or signal quality."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


def audit_timing(path, expected_hz=2048):
    path = Path(path)
    df = pd.read_csv(path, low_memory=False)
    t = df.loc[df.type == "trigger"]
    dt = np.diff(t.start_time.to_numpy(float))
    dx = np.diff(t["index"].to_numpy(float))
    good = (dt > 0) & (dt < 1) & (dx > 0)
    if not good.any():
        raise ValueError(f"No usable trigger intervals in {path}")
    rate = float(np.median(dx[good] / dt[good]))
    estimated = int(t.trig_type.eq("est").sum()) if "trig_type" in t else None
    flat = float(np.mean(np.abs(np.diff(t.start_time - t.movie_time)) < 1e-7))
    flags = []
    if abs(rate / expected_hz - 1) > 0.01:
        flags.append("rate")
    if estimated is not None and estimated > 0.5 * len(t):
        flags.append("majority_estimated")
    if flat > 0.5:
        flags.append("repeated_offset")
    return {
        "file": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "triggers": len(t),
        "estimated": estimated,
        "median_hz": rate,
        "flat_offset_fraction": flat,
        "flags": flags,
    }


if __name__ == "__main__":
    import argparse
    import json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    paths = sorted(p.parse_args().directory.glob("*_timings.csv"))
    if not paths:
        p.error("No timing files found")
    print(json.dumps([audit_timing(path) for path in paths], indent=2))
