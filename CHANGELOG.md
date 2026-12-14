# Changelog

## 0.2.0 (unreleased)

### Changed
- Cross-session and cross-subject evaluation divide the target recording at
  its midpoint. Complete windows and context must fit on either side of the
  optional gap before each half is balanced. Donors keep a separate budget.
- Within-session temporal folds use validation/test cuts at 30% and 70% of
  recording time, with the training half fixed at 50%. Balancing and tier caps
  still happen after assigning complete windows to blocks. Minimum-count
  eligibility remains the responsibility of downstream evaluation.
- Split metadata records recording bounds, support/gap settings and selection
  counts. Downstream preparation owns its prepared-data release identity.
- Example result directories include the package version and temporal settings.
  Recompute scores for 0.2.0 and keep historical results separate.

### Fixed
- Convert filtered voltage to contiguous memory before creating a tensor.
- Use trial 4 as the alternate Full donor for subject 6. Trial 2 is absent.
- Track partial waveform cache offsets separately for each trial.
- Respect the selected donor tier for trial and electrode selection, including
  the 1,000-example Nano budget. Distinguish result paths by regime, tier,
  label mode and model seed.
- Preserve the entire selected single-electrode waveform and save multiple
  tasks under the same output root.
- Use validation windows for MLP early stopping. Score multiclass predictions
  with macro one-vs-rest AUROC. Without validation, fit for the full budget.

## 0.1.8

### Added
- Direct MNI152 / MNI305 coordinates for all 10 Braintreebank subjects, bundled in `neuroprobe/mni_coords/`.
- `BrainTreebankSubject(..., coordinates_type=...)` now accepts `"mni"` (= `"mni152"`), `"mni152"`, and `"mni305"` in addition to `"cortical"` and `"lpi"`.
- `get_electrode_coordinates_mni(version="mni152")` — replaces the previous `NotImplementedError` stub.

### Fixed
- README logo now uses `raw.githubusercontent.com` URL so it renders on PyPI.

## 0.1.7 and earlier

(historical — see git log)
