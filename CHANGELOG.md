# Changelog

## 0.2.0

- Replaced Frame Brightness with Delta Frame Brightness. [#34](https://github.com/insight-neuro/neuroprobe/pull/34)
- Split recordings into disjoint temporal blocks to prevent overlap between training, validation and test samples. [#35](https://github.com/insight-neuro/neuroprobe/pull/35)
- Changed electrode selection in Lite and Nano to preserve anatomical coverage instead of selecting by linear decoding performance. [#36](https://github.com/insight-neuro/neuroprobe/pull/36)
- Corrected stimulus timing in recordings 1/2, 2/4 and 10/1. [#37](https://github.com/insight-neuro/neuroprobe/pull/37)
- Excluded samples that fall outside continuous movie playback. [#38](https://github.com/insight-neuro/neuroprobe/pull/38)
- Removed the Local Optical Flow task, reducing the number of tasks from 15 to 14. [#39](https://github.com/insight-neuro/neuroprobe/pull/39)
- Expanded the Lite cross-subject split to six recording pairs evaluated in both directions. [#40](https://github.com/insight-neuro/neuroprobe/pull/40)
- Moved validation to the training recording for cross-session and cross-subject evaluation. [#41](https://github.com/insight-neuro/neuroprobe/pull/41)
- Changed the default electrode coordinates from cortical to MNI152. [#42](https://github.com/insight-neuro/neuroprobe/pull/42)
- Corrected the sampling rate for subject 9 to 1,024 Hz. [#43](https://github.com/insight-neuro/neuroprobe/pull/43)
- Added `get_within_session_matched_test_sets` to compare cross-session and cross-subject models on the same test examples as within-session models.

## 0.1.8

### Added
- Direct MNI152 / MNI305 coordinates for all 10 Braintreebank subjects, bundled in `neuroprobe/mni_coords/`.
- `BrainTreebankSubject(..., coordinates_type=...)` now accepts `"mni"` (= `"mni152"`), `"mni152"`, and `"mni305"` in addition to `"cortical"` and `"lpi"`.
- `get_electrode_coordinates_mni(version="mni152")` — replaces the previous `NotImplementedError` stub.

### Fixed
- README logo now uses `raw.githubusercontent.com` URL so it renders on PyPI.

## 0.1.7 and earlier

(historical — see git log)
