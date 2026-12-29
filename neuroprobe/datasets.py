from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, TypedDict, Union

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import os, json

try:
    from numpy.typing import NDArray
except ImportError:  # NumPy < 1.21
    if not TYPE_CHECKING:
        NDArray = np.ndarray

from .config import (
    BRAINTREEBANK_SUBJECT_TRIAL_MOVIE_NAME_MAPPING, END_NEURAL_DATA_AFTER_WORD_ONSET,
    NEUROPROBE_GLOBAL_RANDOM_SEED, NEUROPROBE_LITE_ELECTRODES, NEUROPROBE_LITE_MAX_SAMPLES,
    NEUROPROBE_LITE_SUBJECT_TRIALS, NEUROPROBE_NANO_ELECTRODES, NEUROPROBE_NANO_MAX_SAMPLES,
    NEUROPROBE_NANO_SUBJECT_TRIALS, PITCH_VOLUME_FEATURES_DIR, ROOT_DIR,
    SAVE_SUBJECT_TRIAL_DF_DIR, START_NEURAL_DATA_BEFORE_WORD_ONSET, _require_root,
    get_sampling_rate,
    # Keep configuration names exposed by earlier versions of this module.
    DS_DM_TRAIN_SUBJECT_ID, DS_DM_TRAIN_TRIAL_ID, MNI_COORDS_DIR,
    NEURAL_DATA_NONVERBAL_WINDOW_OVERLAP, NEURAL_DATA_NONVERBAL_WINDOW_PADDING_TIME,
    NEUROPROBE_ELECTRODES, NEUROPROBE_FULL_SUBJECT_TRIALS, NEUROPROBE_LITE_CROSS_SUBJECT_PAIRS,
    NEUROPROBE_LITE_N_FOLDS, NEUROPROBE_LONGEST_TRIALS_FOR_SUBJECT, NEUROPROBE_MAX_SAMPLES,
    NEUROPROBE_NANO_N_FOLDS, NEUROPROBE_N_FOLDS, NEUROPROBE_SUBJECT_TRIALS, NEUROPROBE_TASKS,
    NEUROPROBE_TASKS_MAPPING, SAMPLING_RATE,
)
from .braintreebank_subject import BrainTreebankSubject

# Defining the names of evaluations and preparing them for downstream processing
single_float_variables_name_remapping = {
    "pitch": "enhanced_pitch", #"pitch",
    "volume": "rms", #"rms",
    "delta_frame_brightness": "delta_frame_brightness",
    "global_flow": "max_global_magnitude",
    "delta_volume": "delta_rms",
    "gpt2_surprisal": "gpt2_surprisal",
    "word_length": "word_length"
}
classification_variables_name_remapping = {
    "word_head_pos": "bin_head",
    "word_part_speech": "pos"
}
new_pitch_variables = ['enhanced_pitch', 'enhanced_volume', 'delta_enhanced_pitch', 'delta_enhanced_volume', 'raw_pitch', 'raw_volume', 'delta_raw_pitch', 'delta_raw_volume']
single_float_variables = list(single_float_variables_name_remapping.values()) + list(single_float_variables_name_remapping.keys()) + new_pitch_variables
classification_variables = list(classification_variables_name_remapping.values()) + list(classification_variables_name_remapping.keys())
all_tasks = single_float_variables + ["onset", "speech"] + ["face_num", "word_gap", "word_index"] + classification_variables


SampleData = Union[torch.Tensor, Tuple[int, int]]


class SampleMetadata(TypedDict):
    dataset_identifier: str
    subject_id: int
    trial_id: int
    sampling_rate: int


class Sample(TypedDict):
    data: SampleData
    label: int
    electrode_labels: List[str]
    electrode_coordinates: torch.Tensor
    metadata: SampleMetadata


def _brightness_percentiles(words: pd.DataFrame) -> NDArray[np.float64]:
    """Rank absolute one-second slopes among words with similar optical flow."""
    def percentile(values: np.ndarray) -> NDArray[np.float64]:
        # Strict ranks give tied values the same percentile, as for other scalars.
        return np.searchsorted(np.sort(values), values) / len(values)

    # Cross global and local motion quartiles to form up to 16 strata per recording.
    global_bin = (4 * percentile(words["max_global_magnitude"].to_numpy())).astype(int)
    local_bin = (4 * percentile(words["max_vector_magnitude"].to_numpy())).astype(int)
    groups = global_bin + 4 * local_bin
    slopes = words["delta_frame_brightness"].to_numpy()
    ranks = np.empty(len(words))
    for group in np.unique(groups):
        mask = groups == group
        ranks[mask] = percentile(slopes[mask])
    return ranks


class BrainTreebankSubjectTrialBenchmarkDataset(Dataset):
    def __init__(
        self,
        subject: BrainTreebankSubject,
        trial_id: int,
        dtype: torch.dtype,
        eval_name: str,
        output_indices: bool = False,
        binary_tasks: bool = True,
        start_neural_data_before_word_onset: Optional[int] = None,
        end_neural_data_after_word_onset: Optional[int] = None,
        lite: bool = True,
        nano: bool = False,
        random_seed: int = NEUROPROBE_GLOBAL_RANDOM_SEED,
        output_dict: bool = True,
        max_samples: Optional[int] = None,
        always_cache_full_subject: bool = False,
        defer_selection: bool = False,
    ) -> None:
        """
        Args:
            subject (Subject): the subject to evaluate on
            trial_id (int): the trial to evaluate on
            dtype (torch.dtype): the data type of the returned data
            eval_name (str): the name of the variable to evaluate on
                Options for eval_name (from the Neuroprobe paper):
                    delta_frame_brightness, global_flow, face_num, volume, pitch, delta_volume,
                    speech, onset, gpt2_surprisal, word_length, word_gap, word_index, word_head_pos, word_part_speech
            lite (bool, optional): if True, the eval is Neuroprobe (the default), otherwise it is Neuroprobe-Full
            nano (bool, optional): if True, the eval is Neuroprobe-Nano, otherwise it is Neuroprobe-Lite (if lite is True - this is the default)

            output_indices (bool, optional): 
                if True, the dataset will output the indices of the samples in the neural data in a tuple: (index_from, index_to); 
                if False, the dataset will output the neural data directly

            binary_tasks (bool, optional):
                if True, the tasks will all be binary (default).
                if False, the tasks will be multi-class classification with a variable number of classes, as described in the technical paper.

            output_dict (bool, optional): 
                if True, the dataset will output a dictionary with the following keys:
                    "data": the neural data -- either directly or as a tuple (index_from, index_to)
                    "label": the label
                    "electrode_labels": the labels of the electrodes
                If False, the dataset will output a tuple (input, label) or ((index_from, index_to), label) directly
            
            start_neural_data_before_word_onset (int, optional): native samples before each onset (default 0 seconds)
            end_neural_data_after_word_onset (int, optional): native samples after each onset (default 1 second)
            random_seed (int, optional): seed for random operations within this dataset (defaults to NEUROPROBE_GLOBAL_RANDOM_SEED)
            max_samples (int, optional): the maximum number of samples to include in the dataset (defaults to None, which means default limits: none for Neuroprobe-Full, 3500 for Neuroprobe-Lite, 1000 for Neuroprobe-Nano)
            always_cache_full_subject (bool, optional): if True, the dataset will always cache the full subject's neural data (defaults to False)
            defer_selection (bool, optional): expose chronological candidates without balancing or caps,
                so temporal boundary exclusion can happen first. Defaults to False.
        """

        if not isinstance(defer_selection, bool):
            raise TypeError("defer_selection must be a bool")

        assert eval_name in all_tasks, f"eval_name must be one of {all_tasks}, not {eval_name}"

        self.subject = subject
        self.subject_id = subject.subject_id
        self.trial_id = trial_id
        self.eval_name = eval_name
        self.dtype = dtype
        self.binary_tasks = binary_tasks
        self.output_indices = output_indices
        self.sampling_rate = get_sampling_rate(self.subject_id, trial_id)
        if start_neural_data_before_word_onset is None:
            start_neural_data_before_word_onset = int(START_NEURAL_DATA_BEFORE_WORD_ONSET * self.sampling_rate)
        if end_neural_data_after_word_onset is None:
            end_neural_data_after_word_onset = int(END_NEURAL_DATA_AFTER_WORD_ONSET * self.sampling_rate)
        self.start_neural_data_before_word_onset = start_neural_data_before_word_onset
        self.end_neural_data_after_word_onset = end_neural_data_after_word_onset
        self.lite = lite
        self.nano = nano
        self.output_dict = output_dict
        self.max_samples = max_samples
        self.always_cache_full_subject = always_cache_full_subject

        self.electrode_indices_subset: Union[List[int], NDArray[np.intp]]
        self.label_indices: Dict[int, Union[List[int], NDArray[np.intp]]]
        if self.nano:
            nano_electrodes = NEUROPROBE_NANO_ELECTRODES[subject.subject_identifier]
            self.electrode_indices_subset = [subject.electrode_labels.index(e) for e in nano_electrodes if e in subject.electrode_labels]
            self.electrode_labels = [subject.electrode_labels[i] for i in self.electrode_indices_subset]
            subject_trial = (subject.subject_id, self.trial_id)
            assert subject_trial in NEUROPROBE_NANO_SUBJECT_TRIALS, f"Subject {subject.subject_id} trial {self.trial_id} not in NEUROPROBE_NANO_SUBJECT_TRIALS"
        elif self.lite:
            lite_electrodes = NEUROPROBE_LITE_ELECTRODES[subject.subject_identifier]
            self.electrode_indices_subset = [subject.electrode_labels.index(e) for e in lite_electrodes if e in subject.electrode_labels]
            self.electrode_labels = [subject.electrode_labels[i] for i in self.electrode_indices_subset]
            subject_trial = (subject.subject_id, self.trial_id)
            assert subject_trial in NEUROPROBE_LITE_SUBJECT_TRIALS, f"Subject {subject.subject_id} trial {self.trial_id} not in NEUROPROBE_LITE_SUBJECT_TRIALS"
        else:
            # use all electrode labels and indices
            self.electrode_indices_subset = np.arange(len(subject.electrode_labels))
            self.electrode_labels = subject.electrode_labels
        self.electrode_coordinates = subject.get_electrode_coordinates()[self.electrode_indices_subset]

        eval_name_remapped = eval_name
        if eval_name in single_float_variables_name_remapping: eval_name_remapped = single_float_variables_name_remapping[eval_name]
        if eval_name in classification_variables_name_remapping: eval_name_remapped = classification_variables_name_remapping[eval_name]
        self.eval_name_remapped = eval_name_remapped

        words_df_path = os.path.join(SAVE_SUBJECT_TRIAL_DF_DIR, f"subject{self.subject_id}_trial{self.trial_id}_words_df.csv")
        nonverbal_df_path = os.path.join(SAVE_SUBJECT_TRIAL_DF_DIR, f"subject{self.subject_id}_trial{self.trial_id}_nonverbal_df.csv")
        self.all_words_df = pd.read_csv(words_df_path)
        if (self.subject_id, self.trial_id) in ((1, 2), (2, 4), (10, 1), (9, 0)):
            # Rebuilt together by analyses.process_subjects_trials.correct_timing.
            key = f"subject{self.subject_id}_trial{self.trial_id}"
            with np.load(os.path.join(SAVE_SUBJECT_TRIAL_DF_DIR, "corrected_timing.npz")) as timing:
                self.all_words_df[["est_idx", "est_end_idx"]] = timing[key]
                self.nonverbal_df = pd.DataFrame(timing[key + "_nonverbal"])
        else:
            self.nonverbal_df = pd.read_csv(nonverbal_df_path)

        self.movie_name = BRAINTREEBANK_SUBJECT_TRIAL_MOVIE_NAME_MAPPING[f"{self.subject.subject_identifier}_{self.trial_id}"]
        
        if eval_name == "delta_frame_brightness":
            # Magnitude of the least-squares slope of mean HSV value over ±0.5 s from onset.
            # Playback interruptions differ between recordings of the same movie.
            path = os.path.join(SAVE_SUBJECT_TRIAL_DF_DIR, "delta_frame_brightness.npz")
            with np.load(path) as features:
                values = features[f"subject{self.subject_id}_trial{self.trial_id}"]
            self.all_words_df[eval_name] = values[self.all_words_df["original_index"].to_numpy()]
            self.all_words_df = self.all_words_df.dropna(subset=[eval_name]).reset_index(drop=True)

        # Add the original features from braintreebank to the all_words_df
        transcript_file_format = os.path.join(_require_root(ROOT_DIR), f'transcripts/{self.movie_name}/features.csv')
        original_features_df = pd.read_csv(transcript_file_format.format(self.movie_name)).set_index('Unnamed: 0')
        # Add new columns from words_df using original_index mapping
        new_columns = [col for col in original_features_df.columns if col not in self.all_words_df.columns]
        for col in new_columns:
            self.all_words_df[col] = self.all_words_df['original_index'].map(original_features_df[col])
        
        if eval_name in single_float_variables:
            # Grab the new pitch volume features if they exist
            if self.eval_name_remapped in new_pitch_variables:
                pitch_volume_features_path = os.path.join(PITCH_VOLUME_FEATURES_DIR, f"{self.movie_name}_pitch_volume_features.json")
                with open(pitch_volume_features_path, 'r') as f:
                    raw_pitch_volume_features = json.load(f)

                TARGET_DP_FOR_KEYS = 5  # Standard number of decimal places
                normalized_pvf = {}
                for k_str, v_val in raw_pitch_volume_features.items():
                    k_float = float(k_str)
                    normalized_key = f"{k_float:.{TARGET_DP_FOR_KEYS}f}"
                    normalized_pvf[normalized_key] = v_val
                pitch_volume_features = normalized_pvf

                start_times = self.all_words_df['start'].to_list()
                pitch_labels = []
                for start_time_val in start_times:
                    lookup_key = f"{start_time_val:.{TARGET_DP_FOR_KEYS}f}"
                    label = pitch_volume_features[lookup_key][self.eval_name_remapped]
                    pitch_labels.append(label)
                all_labels = np.array(pitch_labels)
            else:
                all_labels = self.all_words_df[self.eval_name_remapped].to_numpy()

            # Get indices for words in top and bottom quartiles
            if eval_name == "delta_frame_brightness":
                label_percentiles = _brightness_percentiles(self.all_words_df)
            else:
                label_percentiles = np.array([np.mean(all_labels < x) for x in all_labels])
            if self.binary_tasks:
                self.label_indices = {
                    1: np.where(label_percentiles > 0.75)[0],
                    0: np.where(label_percentiles < 0.25)[0]
                }
            else:
                self.label_indices = {
                    2: np.where(label_percentiles >= 0.75)[0],
                    1: np.where((label_percentiles < 0.625) & (label_percentiles >= 0.375))[0],
                    0: np.where(label_percentiles < 0.25)[0]
                }
        elif eval_name in ["onset", "speech"]:
            self.label_indices = {
                1: np.where(self.all_words_df["is_onset"].to_numpy() == 1)[0] if eval_name == "onset" else np.arange(len(self.all_words_df)), # positive indices
                0: np.arange(len(self.nonverbal_df)) # negative indices
            }
        elif eval_name == "face_num":
            face_nums = self.all_words_df["face_num"].to_numpy().astype(int)
            if self.binary_tasks:
                self.label_indices = {
                    1: np.where(face_nums > 0)[0],
                    0: np.where(face_nums == 0)[0]
                }
            else:
                self.label_indices = {
                    2: np.where(face_nums > 1)[0],
                    1: np.where(face_nums == 1)[0],
                    0: np.where(face_nums == 0)[0]
                }
        elif eval_name == "word_index":
            word_indices = self.all_words_df["idx_in_sentence"].to_numpy().astype(int)
            if self.binary_tasks:
                self.label_indices = {
                    1: np.where(word_indices == 0)[0],
                    0: np.where(word_indices == 1)[0]
                }
            else:
                self.label_indices = {
                    2: np.where(word_indices >= 2)[0],
                    1: np.where(word_indices == 1)[0],
                    0: np.where(word_indices == 0)[0]
                }
        elif eval_name == "word_head_pos":
            head_pos = self.all_words_df[self.eval_name_remapped].to_numpy().astype(int)
            self.label_indices = {
                1: np.where(head_pos == 0)[0],
                0: np.where(head_pos == 1)[0]
            }
        elif eval_name == "word_part_speech":
            pos = self.all_words_df[self.eval_name_remapped].to_numpy()  
            if self.binary_tasks: 
                self.label_indices = {
                    1: np.where(pos == "VERB")[0],
                    0: np.where(pos == "NOUN")[0]
                }
            else:
                self.label_indices = {
                    5: np.where(pos == "ADV")[0],
                    4: np.where(pos == "ADJ")[0],
                    3: np.where(pos == "DET")[0],
                    2: np.where(pos == "PRON")[0],
                    1: np.where(pos == "VERB")[0],
                    0: np.where(pos == "NOUN")[0]
                }
        elif eval_name == "word_gap":
            gaps = []
            for i in range(1, len(self.all_words_df)):
                if self.all_words_df.iloc[i]['sentence'] != self.all_words_df.iloc[i-1]['sentence']: continue
                gap = self.all_words_df.iloc[i]['start'] - self.all_words_df.iloc[i-1]['end']
                gaps.append(gap)
            word_gap_distribution = np.array(gaps)

            positive_indices = []
            negative_indices = []
            middle_indices = []
            for i in range(1, len(self.all_words_df)):
                if self.all_words_df.iloc[i]['sentence'] != self.all_words_df.iloc[i-1]['sentence']: continue
                gap = self.all_words_df.iloc[i]['start'] - self.all_words_df.iloc[i-1]['end']
                gap_percentile = np.mean(word_gap_distribution < gap)
                if gap_percentile >= 0.75:
                    positive_indices.append(i)
                elif (gap_percentile >= 0.375) and (gap_percentile < 0.625):
                    middle_indices.append(i)
                elif gap_percentile < 0.25:
                    negative_indices.append(i)
            if self.binary_tasks:
                self.label_indices = {
                    1: positive_indices,
                    0: negative_indices
                }
            else:
                self.label_indices = {
                    2: positive_indices,
                    1: middle_indices,
                    0: negative_indices
                }
        else:
            raise ValueError(f"Invalid eval_name: {eval_name}")

        # Require the neural window and brightness fit to lie in one playback
        # interval before either donor sampling or temporal fold selection.
        self.brightness_radius = 0
        if eval_name == "delta_frame_brightness":
            # The furthest frame edge after rounding is 0.521355 s from onset.
            self.brightness_radius = int(np.ceil(0.522 * self.sampling_rate))
        before = max(self.start_neural_data_before_word_onset, self.brightness_radius)
        after = max(self.end_neural_data_after_word_onset, self.brightness_radius)
        with open(os.path.join(SAVE_SUBJECT_TRIAL_DF_DIR, "playback_intervals.json"), encoding="utf-8") as playback:
            intervals = json.load(playback)[f"subject{self.subject_id}_trial{self.trial_id}"]
        self.playback_span = (intervals[0][0], intervals[-1][1])
        for label, indices in self.label_indices.items():
            frame = self.nonverbal_df if eval_name in ("onset", "speech") and label == 0 else self.all_words_df
            onsets = frame.iloc[indices]["est_idx"].to_numpy()
            keep = np.zeros(len(onsets), dtype=bool)
            for lo, hi in intervals:
                keep |= (onsets - before >= lo) & (onsets + after <= hi)
            self.label_indices[label] = np.asarray(indices, dtype=np.int64)[keep]

        self.n_classes = len(self.label_indices)
        self.candidate_samples = None
        if defer_selection:
            # Preserve every candidate until its full support is assigned to a block.
            rows: List[int] = []
            labels: List[int] = []
            candidate_onsets: List[int] = []
            for label, indices in self.label_indices.items():
                frame = self.nonverbal_df if eval_name in ("onset", "speech") and label == 0 else self.all_words_df
                rows.extend(indices)
                labels.extend([label] * len(indices))
                candidate_onsets.extend(frame.iloc[indices]["est_idx"].to_numpy())
            order = np.argsort(candidate_onsets, kind="stable")
            self.candidate_samples = np.column_stack((labels, rows)).astype(np.int64)[order]
        else:
            # Deferred temporal selection owns its RNG; retain legacy draws here only.
            self.rng = np.random.RandomState(random_seed)
            n_samples_each = min([len(self.label_indices[label]) for label in self.label_indices])
            if self.nano:
                n_samples_each = min(n_samples_each, NEUROPROBE_NANO_MAX_SAMPLES//self.n_classes)
            elif self.lite:
                n_samples_each = min(n_samples_each, NEUROPROBE_LITE_MAX_SAMPLES//self.n_classes)
            for label in list(self.label_indices.keys()):
                self.label_indices[label] = np.sort(self.rng.choice(self.label_indices[label], size=n_samples_each, replace=False))
                if self.max_samples is not None: # if max_samples is set, we need to truncate the indices to the max_samples
                    self.label_indices[label] = self.label_indices[label][:self.max_samples//self.n_classes]
        self.n_samples = sum([len(self.label_indices[label]) for label in self.label_indices])

        self.cache_window_from = None
        self.cache_window_to = None
        # Index-only consumers need annotation bounds, not a waveform cache window.
        if not self.output_indices and not self.always_cache_full_subject and self.n_samples:
            starts, ends, _ = self.get_window_bounds()
            self.cache_window_from = max(0, int(starts.min()))
            self.cache_window_to = int(ends.max())

    def get_window_bounds(self) -> Tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
        """Return start/end sample indices and labels without reading neural data."""
        if self.candidate_samples is not None:
            labels, rows = self.candidate_samples.T
        else:
            labels = (np.arange(self.n_samples) + 1) % self.n_classes
            rows = np.empty(self.n_samples, dtype=np.int64)
            for label, indices in self.label_indices.items():
                rows[labels == label] = indices
        onsets = np.empty(self.n_samples, dtype=np.int64)
        for label in self.label_indices:
            selected = labels == label
            frame = self.nonverbal_df if self.eval_name in ("onset", "speech") and label == 0 else self.all_words_df
            onsets[selected] = frame.iloc[rows[selected]]["est_idx"].to_numpy(dtype=np.int64)
        return (onsets - int(self.start_neural_data_before_word_onset),
                onsets + int(self.end_neural_data_after_word_onset), labels.copy())

    def _get_neural_data(
        self,
        window_from: int,
        window_to: int,
        force_output_indices: bool = False,
    ) -> SampleData:
        if not self.output_indices and not force_output_indices:
            self.subject.load_neural_data(self.trial_id, cache_window_from=self.cache_window_from, cache_window_to=self.cache_window_to)
            input = self.subject.get_all_electrode_data(self.trial_id, window_from=window_from, window_to=window_to)
            if self.lite or self.nano:
                input = input[self.electrode_indices_subset]
            return input.to(dtype=self.dtype)
        else:
            return window_from, window_to # just return the window indices

    def _positive_negative_getitem__(
        self,
        idx: int,
        force_output_indices: bool = False,
    ) -> Tuple[SampleData, int]:
        # Standalone datasets retain interleaving; deferred candidates are chronological.
        if self.candidate_samples is None:
            current_label = (idx+1) % self.n_classes
            word_index = self.label_indices[current_label][idx//self.n_classes]
        else:
            current_label, word_index = map(int, self.candidate_samples[idx])
        if self.eval_name in ["onset", "speech"] and (current_label == 0): # for onset and speech, we need to get the nonverbal data
            row = self.nonverbal_df.iloc[word_index]
        else:
            row = self.all_words_df.iloc[word_index]
        est_idx = int(row['est_idx']) - int(self.start_neural_data_before_word_onset)
        est_end_idx = est_idx + int(self.start_neural_data_before_word_onset) + int(self.end_neural_data_after_word_onset)
        input = self._get_neural_data(est_idx, est_end_idx, force_output_indices=force_output_indices)
        return input, current_label
        
        
    def __len__(self) -> int:
        return self.n_samples
    def __getitem__(
        self,
        idx: int,
        force_output_indices: bool = False,
    ) -> Union[Sample, Tuple[SampleData, int]]:
        if idx >= self.n_samples:
            raise IndexError(f"Index {idx} out of bounds for dataset of size {self.n_samples}")
        input, label = self._positive_negative_getitem__(idx, force_output_indices=force_output_indices)
        
        if self.output_dict:
            return {
                "data": input, 
                "label": label, 
                "electrode_labels": self.electrode_labels,
                "electrode_coordinates": self.electrode_coordinates,
                "metadata": {
                    "dataset_identifier": "braintreebank",
                    "subject_id": self.subject.subject_id,
                    "trial_id": self.trial_id,
                    "sampling_rate": self.sampling_rate,
                }
            }
        else:
            return input, label
