from typing import Any, Dict, List, Mapping, Optional, Tuple, TypedDict, Union, cast

import torch
from torch.utils.data import Subset, ConcatDataset
import numpy as np

from .braintreebank_subject import BrainTreebankSubject
from .datasets import BrainTreebankSubjectTrialBenchmarkDataset
from .config import (
    DS_DM_TRAIN_SUBJECT_ID, DS_DM_TRAIN_TRIAL_ID, NEUROPROBE_LITE_CROSS_SUBJECT_PAIRS,
    NEUROPROBE_LITE_MAX_SAMPLES, NEUROPROBE_LITE_SUBJECT_TRIALS,
    NEUROPROBE_LONGEST_TRIALS_FOR_SUBJECT, NEUROPROBE_NANO_MAX_SAMPLES,
    NEUROPROBE_NANO_SUBJECT_TRIALS, get_sampling_rate,
    # Keep configuration names exposed by earlier versions of this module.
    BRAINTREEBANK_SUBJECT_TRIAL_MOVIE_NAME_MAPPING, END_NEURAL_DATA_AFTER_WORD_ONSET,
    MNI_COORDS_DIR, NEURAL_DATA_NONVERBAL_WINDOW_OVERLAP,
    NEURAL_DATA_NONVERBAL_WINDOW_PADDING_TIME, NEUROPROBE_ELECTRODES,
    NEUROPROBE_FULL_SUBJECT_TRIALS, NEUROPROBE_GLOBAL_RANDOM_SEED, NEUROPROBE_LITE_ELECTRODES,
    NEUROPROBE_LITE_N_FOLDS, NEUROPROBE_MAX_SAMPLES, NEUROPROBE_NANO_ELECTRODES,
    NEUROPROBE_NANO_N_FOLDS, NEUROPROBE_N_FOLDS, NEUROPROBE_SUBJECT_TRIALS, NEUROPROBE_TASKS,
    NEUROPROBE_TASKS_MAPPING, PITCH_VOLUME_FEATURES_DIR, ROOT_DIR, SAMPLING_RATE,
    SAVE_SUBJECT_TRIAL_DF_DIR, START_NEURAL_DATA_BEFORE_WORD_ONSET, os,
)
from .temporal_splits import temporal_fold_indices


class Fold(TypedDict):
    train_dataset: Union[Subset, ConcatDataset]
    val_dataset: Union[Subset, ConcatDataset]
    test_dataset: Subset
    temporal_split: Dict[str, Any]


def get_cross_subject_donor(
    test_subject_id: int,
    test_trial_id: int,
    *,
    lite: bool = True,
    nano: bool = False,
) -> Tuple[int, int]:
    """Return the default training recording for a cross-subject target."""
    if lite and not nano:
        target = (test_subject_id, test_trial_id)
        for a, b in NEUROPROBE_LITE_CROSS_SUBJECT_PAIRS:
            if target in (a, b):
                return b if target == a else a
        raise ValueError(f"No Lite cross-subject pair for {target}")
    if test_subject_id == DS_DM_TRAIN_SUBJECT_ID:
        raise ValueError("Cross-subject evaluation requires a different donor subject")
    return DS_DM_TRAIN_SUBJECT_ID, DS_DM_TRAIN_TRIAL_ID


def generate_splits_cross_subject(
    all_subjects: Mapping[int, BrainTreebankSubject],
    test_subject_id: int,
    test_trial_id: int,
    eval_name: str,
    dtype: torch.dtype = torch.float32,
    lite: bool = True,
    nano: bool = False,
    include_all_train_subjects: bool = False,
    binary_tasks: bool = True,
    output_indices: bool = False,
    output_dict: bool = True,
    start_neural_data_before_word_onset: Optional[int] = None,
    end_neural_data_after_word_onset: Optional[int] = None,
    max_samples: Optional[int] = None,
) -> List[Fold]:
    """Generate train/test splits for Cross-Subject evaluation.

    Lite uses a fixed pair of recordings from different people and movies.
    Nano and Full use subject 2 trial 4. With include_all_train_subjects,
    return one evaluation per other Lite (or Nano) recording, filtering only by subject.
    Split each donor's playback span 75/25 for training and validation.
    Reserve the full target for testing. Lite caps are 3500/700/3500.

    Args:
        all_subjects (dict): Dictionary mapping subject IDs to Subject objects
        test_subject_id (int): ID of the subject to use as test set
        test_trial_id (int): ID of the trial/movie to use as test set
        eval_name (str): Name of the evaluation metric to use (e.g. "rms")
        dtype (torch.dtype, optional): Data type for tensors. Defaults to torch.float32.
        lite (bool): if True, the eval is Neuroprobe (the default), otherwise it is Neuroprobe-Full.
        nano (bool): if True, the eval is Neuroprobe-Nano (the default), otherwise it is Neuroprobe (if lite is True)

        output_indices (bool, optional): Whether to output the indices of the neural data. Defaults to False.
        output_dict (bool, optional): Whether to output the dataset as a dictionary with the window indices and the neural data. Defaults to True.
        start_neural_data_before_word_onset (int, optional): Native target samples before word onset.
        end_neural_data_after_word_onset (int, optional): Native target samples after word onset.
        max_samples (int, optional): the maximum number of samples to include in the dataset (defaults to None, which means default limits: none for Neuroprobe-Full, 3500 for Neuroprobe-Lite, 1000 for Neuroprobe-Nano)

    Returns:
        list: A list of dictionaries, each containing:
            - train_dataset (Subset): Training dataset
            - val_dataset (Subset): Validation dataset
            - test_dataset (Subset): Test dataset
            - temporal_split (dict): Target and source bounds and counts
    """
    if include_all_train_subjects:
        trials = NEUROPROBE_NANO_SUBJECT_TRIALS if nano else NEUROPROBE_LITE_SUBJECT_TRIALS
        train_subject_trials = [(subject, trial) for subject, trial in trials if subject != test_subject_id]
    else:
        train_subject_trials = [get_cross_subject_donor(test_subject_id, test_trial_id, lite=lite, nano=nano)]

    options: Dict[str, Any] = dict(
        dtype=dtype, eval_name=eval_name, lite=lite, nano=nano,
        binary_tasks=binary_tasks, output_indices=output_indices, output_dict=output_dict,
        start_neural_data_before_word_onset=start_neural_data_before_word_onset,
        end_neural_data_after_word_onset=end_neural_data_after_word_onset,
    )
    target, = _recording_folds(
        all_subjects[test_subject_id], test_trial_id, target_only=True, max_samples=max_samples,
        **options,
    )
    return [
        _transfer_fold(target, [(all_subjects[subject_id], trial_id)], max_samples, options)
        for subject_id, trial_id in train_subject_trials
    ]


def generate_splits_cross_session(
    test_subject: BrainTreebankSubject,
    test_trial_id: int,
    eval_name: str,
    dtype: torch.dtype = torch.float32,
    lite: bool = True,
    binary_tasks: bool = True,
    output_indices: bool = False,
    output_dict: bool = True,
    start_neural_data_before_word_onset: Optional[int] = None,
    end_neural_data_after_word_onset: Optional[int] = None,
    max_samples: Optional[int] = None,
    include_all_other_trials: bool = False,
) -> List[Fold]:
    """Generate train/test splits for Cross-Session evaluation.

    Split another trial's playback span 75/25 for training and validation.
    Reserve the full target for testing. Lite caps are 3500/700/3500.

    Args:
        test_subject (Subject): Subject object containing brain recording data
        test_trial_id (int): ID of the trial/movie to use as test set
        eval_name (str): Name of the evaluation metric to use (e.g. "rms")
        dtype (torch.dtype, optional): Data type for tensors. Defaults to torch.float32.
        lite (bool): if True, the eval is Neuroprobe (the default), otherwise it is Neuroprobe-Full.

        output_indices (bool, optional): Whether to output the indices of the neural data. Defaults to False.
        output_dict (bool, optional): Whether to output the dataset as a dictionary with the window indices and the neural data. Defaults to True.
        start_neural_data_before_word_onset (int, optional): Native target samples before word onset.
        end_neural_data_after_word_onset (int, optional): Native target samples after word onset.
        max_samples (int, optional): the maximum number of samples to include in the dataset (defaults to None, which means default limits: none for Neuroprobe-Full, 3500 for Neuroprobe-Lite, 1000 for Neuroprobe-Nano)
        include_all_other_trials (bool, optional): Pool eligible donors instead of using the first eligible trial.
    Returns:
        list: A list of dictionaries, each containing:
            - train_dataset (Subset): Training dataset
            - val_dataset (Subset): Validation dataset
            - test_dataset (Subset): Test dataset
            - temporal_split (dict): Target and source bounds and counts
    """
    trials = (
        [trial for subject, trial in NEUROPROBE_LITE_SUBJECT_TRIALS
         if subject == test_subject.subject_id]
        if lite else NEUROPROBE_LONGEST_TRIALS_FOR_SUBJECT[test_subject.subject_id]
    )
    donors = [trial for trial in trials if trial != test_trial_id]
    if not donors:
        raise ValueError("Cross-session evaluation requires a different donor trial")

    options: Dict[str, Any] = dict(
        dtype=dtype, eval_name=eval_name, lite=lite, nano=False,
        binary_tasks=binary_tasks, output_indices=output_indices, output_dict=output_dict,
        start_neural_data_before_word_onset=start_neural_data_before_word_onset,
        end_neural_data_after_word_onset=end_neural_data_after_word_onset,
    )
    target, = _recording_folds(
        test_subject, test_trial_id, target_only=True, max_samples=max_samples,
        **options,
    )
    sources = [(test_subject, trial) for trial in (donors if include_all_other_trials else donors[:1])]
    return [_transfer_fold(target, sources, max_samples, options)]


def _transfer_fold(
    target: Dict[str, Any],
    sources: List[Tuple[BrainTreebankSubject, int]],
    max_samples: Optional[int],
    options: Dict[str, Any],
) -> Fold:
    """Keep each source's time bounds separate from the target clock."""
    cap = None if max_samples is None else max_samples // len(sources)
    folds = []
    for subject, trial in sources:
        # Express the target duration in the donor's native samples.
        ratio = get_sampling_rate(subject.subject_id, trial) / target["temporal_split"]["sampling_rate"]
        source_options = options.copy()
        for key in ("start_neural_data_before_word_onset", "end_neural_data_after_word_onset"):
            if options[key] is not None:
                source_options[key] = round(options[key] * ratio)
        fold, = _recording_folds(subject, trial, source=True, max_samples=cap, **source_options)
        folds.append(fold)
    result = dict(target)
    result["temporal_split"] = dict(target["temporal_split"], sources=[f["temporal_split"] for f in folds])
    for key in ("train_dataset", "val_dataset"):
        result[key] = folds[0][key] if len(folds) == 1 else ConcatDataset([f[key] for f in folds])
    return cast(Fold, result)


def generate_splits_within_session(
    test_subject: BrainTreebankSubject,
    test_trial_id: int,
    eval_name: str,
    dtype: torch.dtype = torch.float32,
    lite: bool = True,
    nano: bool = False,
    binary_tasks: bool = True,
    output_indices: bool = False,
    output_dict: bool = True,
    start_neural_data_before_word_onset: Optional[int] = None,
    end_neural_data_after_word_onset: Optional[int] = None,
    max_samples: Optional[int] = None,
) -> List[Fold]:
    """Generate train/test splits for Within Session evaluation.

    This function creates two recording-time folds for a single subject and movie.
    Neural and brightness label windows must fit inside a block before balancing.
    Empty splits retain their fold IDs.

    Args:
        test_subject (Subject): Subject object containing brain recording data
        test_trial_id (int): ID of the trial/movie to use
        eval_name (str): Name of the evaluation metric to use (e.g. "rms", "word_gap", "pitch", "delta_volume")
        dtype (torch.dtype, optional): Data type for tensors. Defaults to torch.float32.
        lite (bool): if True, the eval is Neuroprobe (the default), otherwise it is Neuroprobe-Full.
        nano (bool): if True, the eval is Neuroprobe-Nano (the default), otherwise it is Neuroprobe (if lite is True)

        # Dataset parameters
        output_indices (bool, optional): Whether to output the indices of the neural data. Defaults to False.
        output_dict (bool, optional): Whether to output the dataset as a dictionary with the window indices and the neural data. Defaults to True.
        start_neural_data_before_word_onset (int, optional): Native target samples before word onset.
        end_neural_data_after_word_onset (int, optional): Native target samples after word onset.
        max_samples (int, optional): Total per-fold budget, divided across train/val/test. Defaults to tier limits: none for Full, 3500 for Lite, 1000 for Nano.

    Returns:
        list: A list of dictionaries, each containing:
            - train_dataset (BrainTreebankSubjectTrialBenchmarkDataset): Training dataset
            - val_dataset (BrainTreebankSubjectTrialBenchmarkDataset): Validation dataset
            - test_dataset (BrainTreebankSubjectTrialBenchmarkDataset): Test dataset
            - temporal_split (dict): Protocol, block bounds in sample indices, settings and class counts
    """
    folds = _recording_folds(
        test_subject, test_trial_id, max_samples=max_samples,
        dtype=dtype, eval_name=eval_name, lite=lite, nano=nano,
        binary_tasks=binary_tasks, output_indices=output_indices, output_dict=output_dict,
        start_neural_data_before_word_onset=start_neural_data_before_word_onset,
        end_neural_data_after_word_onset=end_neural_data_after_word_onset,
    )
    # Within-session folds always contain all three partitions.
    return cast(List[Fold], folds)


def get_within_session_matched_test_sets(transfer_fold: Fold) -> Tuple[Subset, Subset]:
    """Return the two within-session test sets for a transfer target, in fold order.

    Score the same fitted transfer model on each set and average the two AUROCs.
    For leaderboard scores, keep using transfer_fold["test_dataset"].
    """
    split = transfer_fold["temporal_split"]
    if "sources" not in split:
        raise ValueError("Expected a cross-session or cross-subject fold")
    # Balancing can omit matched examples from the standard transfer test set.
    target = cast(BrainTreebankSubjectTrialBenchmarkDataset, transfer_fold["test_dataset"].dataset)
    first, second = _select_folds(
        target, split["recording_bounds_samples"][1], max_samples=split["max_samples"]
    )
    return first["test_dataset"], second["test_dataset"]


def _recording_folds(
    test_subject: BrainTreebankSubject,
    test_trial_id: int,
    *,
    target_only: bool = False,
    source: bool = False,
    max_samples: Optional[int],
    lite: bool,
    nano: bool,
    start_neural_data_before_word_onset: Optional[int],
    end_neural_data_after_word_onset: Optional[int],
    **dataset_options: Any,
) -> List[Dict[str, Any]]:
    """Select complete windows before any tier cap or balancing."""
    if max_samples is not None and (isinstance(max_samples, bool) or not isinstance(max_samples, (int, np.integer)) or max_samples < 1):
        raise ValueError("max_samples must be a positive integer or None")
    for name, value in (("start_neural_data_before_word_onset", start_neural_data_before_word_onset),
                        ("end_neural_data_after_word_onset", end_neural_data_after_word_onset)):
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer sample count")
    if not start_neural_data_before_word_onset and end_neural_data_after_word_onset == 0:
        raise ValueError("The target window must contain at least one sample")
    dataset = BrainTreebankSubjectTrialBenchmarkDataset(
        test_subject, test_trial_id, **dataset_options,
        start_neural_data_before_word_onset=start_neural_data_before_word_onset,
        end_neural_data_after_word_onset=end_neural_data_after_word_onset,
        lite=lite, nano=nano, defer_selection=True,
    )
    recording_n_samples = test_subject.get_trial_n_samples(test_trial_id)
    if dataset.cache_window_to is not None:
        # The full candidate pool can include edge-crossing targets which the
        # selector drops; never extend the waveform cache beyond the recording.
        dataset.cache_window_to = min(dataset.cache_window_to, recording_n_samples)
    return _select_folds(
        dataset, recording_n_samples, max_samples=max_samples, source=source, target_only=target_only
    )


def _select_folds(
    dataset: BrainTreebankSubjectTrialBenchmarkDataset,
    recording_n_samples: int,
    *,
    max_samples: Optional[int],
    source: bool = False,
    target_only: bool = False,
) -> List[Dict[str, Any]]:
    budget = NEUROPROBE_NANO_MAX_SAMPLES if dataset.nano else NEUROPROBE_LITE_MAX_SAMPLES if dataset.lite else None
    if budget is not None and not (source or target_only):
        # Retain the historical tier's attainable total cap, without discarding
        # candidates before they have been assigned to a temporal block.
        budget = min(budget, dataset.n_classes * min(len(indices) for indices in dataset.label_indices.values()))
    if max_samples is not None:
        budget = max_samples if budget is None else min(budget, max_samples)
    starts, ends, labels = dataset.get_window_bounds()
    label_bounds = None
    radius = dataset.brightness_radius
    if radius:
        onsets = starts + dataset.start_neural_data_before_word_onset
        label_bounds = (onsets - radius, onsets + radius)
    # A missing class has no balanced budget; pass uncapped and let the selector
    # retain empty splits with explicit class counts rather than raising here.
    folds = temporal_fold_indices(
        starts, ends, labels, recording_n_samples=recording_n_samples,
        sampling_rate=dataset.sampling_rate, n_classes=dataset.n_classes,
        max_samples=budget if budget else None, target_only=target_only,
        source_span=dataset.playback_span if source else None,
        label_bounds=label_bounds,
    )
    result = []
    for fold in folds:
        if source or target_only:
            fold["temporal_split"].update(subject_id=dataset.subject_id, trial_id=dataset.trial_id)
        output: Dict[str, Any] = {"temporal_split": fold["temporal_split"]}
        for split, indices in fold["indices"].items():
            # PyTorch subsets accept NumPy indices and carry extra benchmark metadata.
            subset: Any = Subset(dataset, indices)  # type: ignore[arg-type]
            subset.electrode_coordinates = dataset.electrode_coordinates
            subset.electrode_labels = dataset.electrode_labels
            subset.temporal_block_samples = tuple(fold["temporal_split"]["blocks_samples"][split])
            output[f"{split}_dataset"] = subset
        result.append(output)
    return result

# For backwards compatibility
generate_splits_DS_DM = generate_splits_cross_subject
generate_splits_SS_DM = generate_splits_cross_session
generate_splits_SS_SM = generate_splits_within_session

# For flexibility in function naming convention
generate_splits_CrossSubject = generate_splits_cross_subject
generate_splits_CrossSession = generate_splits_cross_session
generate_splits_WithinSession = generate_splits_within_session
