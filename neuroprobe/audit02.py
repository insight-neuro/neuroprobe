"""Audit the 0.2 Lite design without fitting models or loading waveforms."""

import argparse
import csv
import gzip
import json
from pathlib import Path

from . import BrainTreebankSubject, config
from .protocol02 import HALF, HZ, Recording, digest, transfer, within


def verify(row):
    """Check assignment integrity and the minimum raw interval gap in a single fold."""
    payload = {k: v for k, v in row.items() if k != "sha256"}
    if row["sha256"] != digest(payload):
        raise ValueError("Manifest checksum mismatch")
    p = row["partitions"]
    if set(p) != {"train", "val", "test"}:
        raise ValueError("Incomplete fold")
    for part in p.values():
        lo, hi = part["bounds"]
        events = part["events"]
        if (
            len(events) != part["n"]
            or any(not lo <= t <= hi - HZ or y not in (0, 1) for t, y in events)
            or 2 * sum(y for _, y in events) != len(events)
        ):
            raise ValueError("Invalid window or count")
    names = ["val", "test"]
    if row["source"] == row["target"]:
        names.append("train")
    ordered = sorted(p[k]["bounds"] for k in names)
    for a, b in zip(ordered, ordered[1:]):
        if b[0] - a[1] < HZ:
            raise ValueError("Guard violated")


def candidates(data):
    for rec in data:
        for rule in ("fixed", "midpoint", "constrained"):
            for row in within(rec, rule):
                yield "within", row
    for target in data:
        for source in data:
            if source.movie == target.movie:
                continue
            regime = "session" if source.sid == target.sid else "subject"
            for reference in ("source", "target_validation"):
                for row in transfer(source, target, reference):
                    yield regime, row


def audit(data, directory, save_events=False):
    directory.mkdir(parents=True, exist_ok=False)
    with (directory / "recordings.json").open("w") as f:
        json.dump([r.provenance for r in data], f, indent=2)
    counts = {}
    with (directory / "coverage.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "regime",
                "reference",
                "rule",
                "source",
                "target",
                "task",
                "fold",
                "train",
                "val",
                "test",
                "cut",
                "digest",
            ]
        )
        for regime, row in candidates(data):
            verify(row)
            p = row["partitions"]
            n = [p[k]["n"] for k in ("train", "val", "test")]
            key = "/".join((regime, row["reference"], row["rule"]))
            stats = counts.setdefault(
                key, {"folds": 0, "empty": 0, "below100": 0, "below200": 0, "minima": n}
            )
            stats["folds"] += 1
            stats["empty"] += int(min(n) == 0)
            stats["below100"] += int(min(n) < 100)
            stats["below200"] += int(min(n) < 200)
            stats["minima"] = list(map(min, stats["minima"], n))
            pair = [
                str(row[k]["subject"]) + "_" + str(row[k]["trial"])
                for k in ("source", "target")
            ]
            writer.writerow(
                [
                    regime,
                    row["reference"],
                    row["rule"],
                    *pair,
                    row["task"],
                    row["fold"],
                    *n,
                    p["val"]["bounds"][1] + HALF,
                    row["sha256"],
                ]
            )
            if save_events:
                with gzip.open(
                    directory / (row["sha256"] + ".json.gz"), "wt"
                ) as stream:
                    json.dump(row, stream)
    (directory / "summary.json").write_text(json.dumps(counts, indent=2) + "\n")
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="New directory for the results")
    p.add_argument(
        "--save-events",
        action="store_true",
        help="Also save per-fold manifests locally",
    )
    p.add_argument(
        "--lengths",
        type=Path,
        help="Metadata-only mode. JSON mapping subject_trial to H5 sample count",
    )
    args = p.parse_args()
    lengths = json.loads(args.lengths.read_text()) if args.lengths else None
    data = []
    for sid, trial in config.NEUROPROBE_LITE_SUBJECT_TRIALS:
        length = lengths[f"{sid}_{trial}"] if lengths is not None else None
        data.append(Recording.load(BrainTreebankSubject(sid), trial, length=length))
    print(json.dumps(audit(data, args.output, args.save_events), indent=2))


if __name__ == "__main__":
    main()
