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


def _source_parts(data):
    """Pool the middle fifth of each source quintile for validation."""
    n = data.subject.get_trial_n_samples(data.trial_id)
    train, val = [], []
    start = 0
    for percent in range(8, 100, 20):
        left = (n * percent + 99) // 100
        right = (n * (percent + 4) + 99) // 100
        train.append((start, left - _HALF_GAP))
        val.append((left + _HALF_GAP, right - _HALF_GAP))
        start = right + _HALF_GAP
    train.append((start, n))
    # Time fractions and example budgets are independent. Keep the full training cap.
    return _partition(data, train), _partition(data, val, 0.2)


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

    Hold out each recording half in turn. Split its eligible time span at the midpoint.
    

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
    halves = [(0, mid - _HALF_GAP), (mid + _HALF_GAP, n)]
    # All tasks share the word + nonverbal timeline and the canonical 1 s window.
    times = np.concatenate([df.est_idx.to_numpy(dtype=np.int64)
                            for df in (dataset.all_words_df, dataset.nonverbal_df)])
    folds = []
    for i, (lo, hi) in enumerate(halves):
        eligible = times[(times >= lo) & (times + SAMPLING_RATE <= hi)]
        if not len(eligible):
            raise ValueError(f"No eligible events in recording half {i}")
        cut = (eligible.min() + eligible.max() + 1) // 2
        folds.append(dict(
            train_dataset=_partition(dataset, [halves[1 - i]], 0.5),
            val_dataset=_partition(dataset, [(lo, cut - _HALF_GAP)], 0.25),
            test_dataset=_partition(dataset, [(cut + _HALF_GAP, hi)], 0.25),
        ))
    return folds

# For backwards compatibility
generate_splits_DS_DM = generate_splits_cross_subject
generate_splits_SS_DM = generate_splits_cross_session
generate_splits_SS_SM = generate_splits_within_session

# For flexibility in function naming convention
generate_splits_CrossSubject = generate_splits_cross_subject
generate_splits_CrossSession = generate_splits_cross_session
generate_splits_WithinSession = generate_splits_within_session
