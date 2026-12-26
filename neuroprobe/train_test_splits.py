import torch
from torch.utils.data import Subset, ConcatDataset
import numpy as np

from .datasets import BrainTreebankSubjectTrialBenchmarkDataset
from .config import *


# Reserve one second between blocks. Coordinates are half-open raw sample intervals.
_HALF_GAP = SAMPLING_RATE // 2


def _partition(data, intervals, fraction=1):
    """Filter full windows first, then balance and cap the pooled intervals."""
    onset, labels, rows = data.candidates.T
    if data.start_neural_data_before_word_onset + data.end_neural_data_after_word_onset <= 0:
        raise ValueError("Window duration must be positive")
    start = onset - data.start_neural_data_before_word_onset
    end = onset + data.end_neural_data_after_word_onset
    if data.eval_name == "word_gap":
        words = data.all_words_df.est_idx.to_numpy(dtype=np.int64)
        start = np.minimum(start, words[rows - 1])
    keep = np.zeros(len(rows), dtype=bool)
    for lo, hi in intervals:
        keep |= (start >= lo) & (end <= hi)

    groups = [np.flatnonzero(keep & (labels == label)) for label in data.label_indices]
    count = min(map(len, groups))
    cap = NEUROPROBE_LITE_MAX_SAMPLES if data.lite else None
    if data.nano:
        cap = NEUROPROBE_NANO_MAX_SAMPLES
    for limit in (cap, data.max_samples):
        if limit is not None:
            count = min(count, int(limit * fraction) // data.n_classes)
    if count < 1:
        raise ValueError(f"No balanced split for {data.subject_id}/{data.trial_id} "
                         f"{data.eval_name} in {intervals}, class counts {list(map(len, groups))}")
    rng = np.random.RandomState(NEUROPROBE_GLOBAL_RANDOM_SEED)
    chosen = np.concatenate([rng.choice(group, count, replace=False) for group in groups])
    # Return chronological windows without exposing labels via alternating row order.
    part = Subset(data, np.sort(chosen).tolist())
    part.electrode_coordinates = data.electrode_coordinates
    part.electrode_labels = data.electrode_labels
    return part


# Start of the 20% validation block, as a percentage of the source interval.
# (subject, trial) -> (first half, second half, whole recording).
# Freeze the binary Lite boundaries across tasks, models and window lengths.
# Among starts 10, 20, ..., 70, maximize the smallest fraction of the train
# or validation cap filled across all 15 tasks. Prefer the center, then earlier.
_VALIDATION_START = {
    (1, 1): (50, 10, 60), (1, 2): (50, 70, 20),
    (2, 0): (70, 50, 40), (2, 4): (10, 10, 30),
    (3, 0): (20, 20, 60), (3, 1): (20, 60, 30),
    (4, 0): (40, 20, 10), (4, 1): (20, 30, 60),
    (7, 0): (70, 20, 70), (7, 1): (20, 30, 10),
    (10, 0): (30, 10, 40), (10, 1): (50, 30, 20),
}


def _source_parts(data, *, half=None):
    """Reserve one contiguous validation block inside the training side."""
    n = data.subject.get_trial_n_samples(data.trial_id)
    lo, hi = (0, n) if half is None else half
    # Center the block on recordings outside the Lite set.
    first, second, whole = _VALIDATION_START.get((data.subject_id, data.trial_id), (40, 40, 40))
    percent = whole if half is None else (first if lo == 0 else second)
    left = lo + ((hi - lo) * percent + 99) // 100
    right = lo + ((hi - lo) * (percent + 20) + 99) // 100
    start = lo + _HALF_GAP if lo > 0 else lo
    stop = hi - _HALF_GAP if hi < n else hi
    train = [(start, left - _HALF_GAP), (right + _HALF_GAP, stop)]
    val = [(left + _HALF_GAP, right - _HALF_GAP)]
    # Reserving validation time does not reduce the source training cap.
    budget = 1 if half is None else 0.5
    return _partition(data, train, budget), _partition(data, val, 0.2 * budget)


def _target(data):
    return _partition(data, [(0, data.subject.get_trial_n_samples(data.trial_id))])


def generate_splits_cross_subject(all_subjects, test_subject_id, test_trial_id, eval_name, dtype=torch.float32,
                          lite=True, nano=False,

                          include_all_train_subjects=False, # if True, include all other subjects for training (defaults to False). If False, only include subject 2 trial 4
                          
                          # Dataset parameters
                          binary_tasks=True,
                          output_indices=False, # if True, the dataset will return the window indices instead of the neural data
                          output_dict=True, # if True, the dataset will return a dictionary with the window indices and the neural data
                          start_neural_data_before_word_onset=int(START_NEURAL_DATA_BEFORE_WORD_ONSET * SAMPLING_RATE), 
                          end_neural_data_after_word_onset=int(END_NEURAL_DATA_AFTER_WORD_ONSET * SAMPLING_RATE),
                          max_samples=None):
    """Generate train/test splits for Cross-Subject evaluation.
    
    Train and validate on each source recording. Reserve the target subject for scoring.

    Args:
        all_subjects (dict): Dictionary mapping subject IDs to Subject objects
        test_subject_id (int): ID of the subject to use as test set
        test_trial_id (int): ID of the trial/movie to use as test set
        eval_name (str): Name of the evaluation metric to use (e.g. "rms")
        dtype (torch.dtype, optional): Data type for tensors. Defaults to torch.float32.
        lite (bool): if True, the eval is Neuroprobe (the default), otherwise it is Neuroprobe-Full.
        nano (bool): if True, the eval is Neuroprobe-Nano (the default), otherwise it is Neuroprobe (if lite is True)

        # Dataset parameters
        output_indices (bool, optional): Whether to output the indices of the neural data. Defaults to False.
        output_dict (bool, optional): Whether to output the dataset as a dictionary with the window indices and the neural data. Defaults to True.
        start_neural_data_before_word_onset (int, optional): Number of samples before the word onset to start the neural data. Defaults to START_NEURAL_DATA_BEFORE_WORD_ONSET.
        end_neural_data_after_word_onset (int, optional): Number of samples after the word onset to end the neural data. Defaults to END_NEURAL_DATA_AFTER_WORD_ONSET.
        max_samples (int, optional): the maximum number of samples to include in the dataset (defaults to None, which means default limits: none for Neuroprobe-Full, 3500 for Neuroprobe-Lite, 1000 for Neuroprobe-Nano)
        
    Returns:
        list: A list of dictionaries, each containing:
            - train_dataset (Dataset): Training dataset
            - val_dataset (Dataset): Validation dataset
            - test_dataset (Dataset): Test dataset
    """
    if include_all_train_subjects:
        trials = NEUROPROBE_NANO_SUBJECT_TRIALS if nano else NEUROPROBE_LITE_SUBJECT_TRIALS
        train_subject_trials = [(sid, trial) for sid, trial in trials if sid != test_subject_id]
    else:
        train_subject_trials = [(DS_DM_TRAIN_SUBJECT_ID, DS_DM_TRAIN_TRIAL_ID)]
        if test_subject_id == DS_DM_TRAIN_SUBJECT_ID:
            raise ValueError("Test subject cannot be the same as the training subject.")

    options = dict(dtype=dtype, eval_name=eval_name, binary_tasks=binary_tasks, output_indices=output_indices,
                   output_dict=output_dict, lite=lite, nano=nano, max_samples=max_samples, defer_selection=True,
                   start_neural_data_before_word_onset=start_neural_data_before_word_onset,
                   end_neural_data_after_word_onset=end_neural_data_after_word_onset)
    target = _target(BrainTreebankSubjectTrialBenchmarkDataset(all_subjects[test_subject_id], test_trial_id, **options))
    datasets = []
    for sid, trial in train_subject_trials:
        source = BrainTreebankSubjectTrialBenchmarkDataset(all_subjects[sid], trial, **options)
        train, val = _source_parts(source)
        datasets.append(dict(train_dataset=train, val_dataset=val, test_dataset=target))
    return datasets
    

def generate_splits_cross_session(test_subject, test_trial_id, eval_name, dtype=torch.float32,
                          lite=True,
                          
                          # Dataset parameters
                          binary_tasks=True,
                          output_indices=False, # if True, the dataset will return the window indices instead of the neural data
                          output_dict=True, # if True, the dataset will return a dictionary with the window indices and the neural data
                          start_neural_data_before_word_onset=int(START_NEURAL_DATA_BEFORE_WORD_ONSET * SAMPLING_RATE), 
                          end_neural_data_after_word_onset=int(END_NEURAL_DATA_AFTER_WORD_ONSET * SAMPLING_RATE),
                          max_samples=None, include_all_other_trials=False):
    """Generate train/test splits for Cross-Session evaluation.
    
    Train and validate on the other movie(s). Reserve the entire target movie for scoring.

    Args:
        test_subject (Subject): Subject object containing brain recording data
        test_trial_id (int): ID of the trial/movie to use as test set
        eval_name (str): Name of the evaluation metric to use (e.g. "rms")
        dtype (torch.dtype, optional): Data type for tensors. Defaults to torch.float32.
        lite (bool): if True, the eval is Neuroprobe (the default), otherwise it is Neuroprobe-Full.

        # Dataset parameters
        output_indices (bool, optional): Whether to output the indices of the neural data. Defaults to False.
        output_dict (bool, optional): Whether to output the dataset as a dictionary with the window indices and the neural data. Defaults to True.
        start_neural_data_before_word_onset (int, optional): Number of samples before the word onset to start the neural data. Defaults to START_NEURAL_DATA_BEFORE_WORD_ONSET.
        end_neural_data_after_word_onset (int, optional): Number of samples after the word onset to end the neural data. Defaults to END_NEURAL_DATA_AFTER_WORD_ONSET.
        max_samples (int, optional): the maximum number of samples to include in the dataset (defaults to None, which means default limits: none for Neuroprobe-Full, 3500 for Neuroprobe-Lite, 1000 for Neuroprobe-Nano)
        include_all_other_trials (bool, optional): if True, include all other trials for training (defaults to False). If False, only include the longest trial for training (NOTE: for Neuroprobe, there is no choice).
    Returns:
        list: A list of dictionaries, each containing:
            - train_dataset (Dataset): Training dataset
            - val_dataset (Dataset): Validation dataset
            - test_dataset (Dataset): Test dataset
    """
    sid = test_subject.subject_id
    trials = ([trial for subject, trial in NEUROPROBE_LITE_SUBJECT_TRIALS if subject == sid]
              if lite else NEUROPROBE_LONGEST_TRIALS_FOR_SUBJECT[sid])
    sources = [trial for trial in trials if trial != test_trial_id]
    if not sources:
        raise ValueError("Cross-session evaluation requires a second recording")
    if not include_all_other_trials:
        sources = sources[:1]

    def dataset(trial, budget):
        return BrainTreebankSubjectTrialBenchmarkDataset(
            test_subject, trial, dtype=dtype, eval_name=eval_name, binary_tasks=binary_tasks,
            output_indices=output_indices, output_dict=output_dict, lite=lite, defer_selection=True,
            start_neural_data_before_word_onset=start_neural_data_before_word_onset,
            end_neural_data_after_word_onset=end_neural_data_after_word_onset, max_samples=budget)

    budget = None if max_samples is None else max_samples // len(sources)
    train, val = zip(*[_source_parts(dataset(trial, budget)) for trial in sources])
    return [dict(train_dataset=train[0] if len(train) == 1 else ConcatDataset(train),
                 val_dataset=val[0] if len(val) == 1 else ConcatDataset(val),
                 test_dataset=_target(dataset(test_trial_id, max_samples)))]


def generate_splits_within_session(test_subject, test_trial_id, eval_name, dtype=torch.float32,
                          lite=True, nano=False,
                          
                          # Dataset parameters
                          binary_tasks=True,
                          output_indices=False, # if True, the dataset will return the window indices instead of the neural data
                          output_dict=True, # if True, the dataset will return a dictionary with the window indices and the neural data
                          start_neural_data_before_word_onset=int(START_NEURAL_DATA_BEFORE_WORD_ONSET * SAMPLING_RATE), 
                          end_neural_data_after_word_onset=int(END_NEURAL_DATA_AFTER_WORD_ONSET * SAMPLING_RATE),
                          max_samples=None):
    """Generate train/test splits for Within Session evaluation.

    Train and validate on one half, test on the other, then swap halves.
    One validation block covers 20% of the training half before guards.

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
        start_neural_data_before_word_onset (int, optional): Number of samples before the word onset to start the neural data. Defaults to START_NEURAL_DATA_BEFORE_WORD_ONSET.
        end_neural_data_after_word_onset (int, optional): Number of samples after the word onset to end the neural data. Defaults to END_NEURAL_DATA_AFTER_WORD_ONSET.
        max_samples (int, optional): the maximum number of samples to include in the dataset (defaults to None, which means default limits: none for Neuroprobe-Full, 3500 for Neuroprobe-Lite, 1000 for Neuroprobe-Nano)

    Returns:
        list: A list of dictionaries, each containing:
            - train_dataset (Dataset): Training dataset
            - val_dataset (Dataset): Validation dataset
            - test_dataset (Dataset): Test dataset
    """

    dataset = BrainTreebankSubjectTrialBenchmarkDataset(test_subject, test_trial_id, dtype=dtype, eval_name=eval_name, 
                                                        binary_tasks=binary_tasks, output_indices=output_indices, output_dict=output_dict, start_neural_data_before_word_onset=start_neural_data_before_word_onset, end_neural_data_after_word_onset=end_neural_data_after_word_onset,
                                                        lite=lite, nano=nano, max_samples=max_samples, defer_selection=True)

    n = test_subject.get_trial_n_samples(test_trial_id)
    mid = (n + 1) // 2
    folds = []
    for source, target in [((mid, n), (0, mid - _HALF_GAP)),
                           ((0, mid), (mid + _HALF_GAP, n))]:
        train, val = _source_parts(dataset, half=source)
        test = _partition(dataset, [target], 0.5)
        folds.append(dict(train_dataset=train, val_dataset=val, test_dataset=test))
    return folds

# For backwards compatibility
generate_splits_DS_DM = generate_splits_cross_subject
generate_splits_SS_DM = generate_splits_cross_session
generate_splits_SS_SM = generate_splits_within_session

# For flexibility in function naming convention
generate_splits_CrossSubject = generate_splits_cross_subject
generate_splits_CrossSession = generate_splits_cross_session
generate_splits_WithinSession = generate_splits_within_session
