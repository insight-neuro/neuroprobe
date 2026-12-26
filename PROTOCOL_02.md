# Neuroprobe 0.2 protocol experiment

Use this branch to compare **event assignments before training any models**. It contains a fixed temporal prototype in the public split functions and a separate candidate generator in `neuroprobe.protocol02`. The latter builds the manifests for this audit. A final protocol has not been adopted. Neither set of results belongs on the 0.1 leaderboard.

## Reproduce the audit

Use a local checkout and the standard BrainTreebank Lite files including timing CSVs, localization, channel labels, corrupted_elec.json, movie features and H5 files. Only H5 shapes are read. No waveform, checkpoint, prediction or score is needed.

```sh
python -m pip install -e .
export ROOT_DIR_BRAINTREEBANK=/path/to/braintreebank
python -m neuroprobe.timing_audit "$ROOT_DIR_BRAINTREEBANK/subject_timings"
python -m neuroprobe.audit02 ./audit-02 --save-events
```

Use a fresh output directory. Omit `--save-events` for summary and coverage only. With H5s stored remotely, pass `--lengths PATH` containing a JSON object keyed by subject_trial (e.g. `"1_1"`) with the exact sample count for each of the 12 files. Never approximate duration using the last aligned word.

`summary.json` reports empty folds, folds below 100 and 200 examples in any partition, and minima in train, validation, test order. `coverage.csv` identifies the source, target, cut sample, task, fold and manifest digest. `recordings.json` records input fingerprints, contact identities and timing warnings. Per-fold gzip JSON files contain pairs of onset sample and binary label for each partition. Keep them local. The digest covers the settings and events, excluding its own field. A matching digest is a reproducibility check, not proof of compliant model training.

## Candidate design

All 15 Lite tasks use one second from the onset at 2,048 Hz, half-open bounds, a one-second gap and seed 42. Reject complete windows crossing a boundary before balancing each partition independently. The preceding word must also fit for gap annotations. Cap within-session counts at 1,750/874/874 after rounding to class pairs. Use a fixed, outcome-independent montage chosen by permuting contiguous contact runs with NumPy seed [42, subject ID], retaining runs of at least two contacts up to 120. The bundled lists fix the exact order. Missing contacts are an error.

**Within-session.** Hold out each recording half in turn. Fit scalar ranks on the opposite training half before sampling. Compare these shared cuts.

1. Fixed cuts at 30% and 70% of recording duration.
2. Midpoint of the earliest and latest eligible speech-task candidate onsets in the held-out half. This covers all aligned words and nonverbal examples.
3. Project that midpoint onto the nearest cut allowing at least 50 members of each class on both sides for every task. The lower bound is the latest 50th-earliest window end plus half the guard. The upper bound is the earliest 50th-latest support start minus half the guard. Fail on an empty intersection. This uses held-out annotation counts during benchmark design. It is stratification and must be disclosed and frozen before scoring. The floor is a coverage diagnostic and carries no statistical power guarantee.

**Transfer.** Train on a different movie. Split the target at its recording midpoint. Compare using training-movie scalar ranks everywhere with using the first target half's annotation distribution to define both target partitions. The latter evaluates relative features and uses target stimulus information in benchmark preparation. It gives each donor the same target examples. It does not license model access to target validation labels. Keep source-only selection and labeled target adaptation separate. Test all directions between a participant's two movies and every different-subject, different-title pair. These comparisons share targets. They are not independent replicates.

## Before a release

- Resolve timing warnings against independent synchronization evidence. Flagged files remain in the coverage study. Rebuild and version alignments after any repairs. Do not remove people because of poor decoding.
- Select and freeze one manifest per task and fold, separate from model settings. Use the same event IDs for every entrant. Validate actual feature context, filtering and normalization within blocks. The one-second audit covers raw windows only.
- Integrate the chosen manifest into readers and example runners. Keep the historical release and submissions reproducible. Version the validator and leaderboard before accepting scores. Require contact order, recording checksums, pretraining recordings, target access, preprocessing fit sets and compute disclosures.
- Report results by task and participant. Compare paired differences after aggregating within participant. Check sensitivity to donor, thresholds, multiclass labels and speech-dominated tasks. Validate acoustic and time controls before interpreting maps.
