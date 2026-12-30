# Submitting to the Neuroprobe Leaderboard

This document describes the steps which you must follow to submit your results to the public Neuroprobe leaderboard at [https://neuroprobe.dev](https://neuroprobe.dev). 

To get a sense of how to use Neuroprobe to evaluate your models, please check out the `quickstart.ipynb` notebook at [examples/quickstart.ipynb](https://github.com/azaho/neuroprobe/blob/main/examples/quickstart.ipynb).
For more advanced examples, please see the rest of the [examples/](https://github.com/azaho/neuroprobe/blob/main/examples/) directory!

## Benchmark version

Both boards accept new submissions. Create a directory named `MODELNAME_AUTHORFIRSTNAME_AUTHORLASTNAME_DAY_MONTH_YEAR` under the matching version.

| Board | Directory | Tasks | Test recordings per split |
| --- | --- | --- | --- |
| [v0.1](https://neuroprobe.dev/) (default) | `leaderboard/v0.1/` | 15, including `frame_brightness` and `local_flow` | 12, except Cross-Subject uses 10 (excludes subject 2) |
| [v0.2](https://neuroprobe.dev/?version=v0.2) | `leaderboard/v0.2/` | 14, replacing those two tasks with `delta_frame_brightness` | 12, including subject 2 for Cross-Subject |

In `metadata.json`, set `neuroprobe_version` to the exact package version from the evaluation environment, e.g. `"0.1.8"` or `"0.2.0.dev14"`. Check `neuroprobe.__version__` in that environment. Only the original submissions listed in [historical.txt](leaderboard/v0.1/historical.txt) may use `"0.1.*"` for an unknown patch release.

Use the splits and Lite electrodes from the version you evaluated. For v0.1, follow the [v0.1.8 examples](https://github.com/insight-neuro/neuroprobe/tree/v0.1.8/examples). The examples below use v0.2. The v0.2 board accepts 0.2.x releases and compatible builds 0.2.0.dev11 through dev14. Use MNI coordinates and reuse older results only when the model inputs are unchanged.

### Multiclass results

Use `leaderboard/v0.2-multiclass/` for v0.2 runs with `binary_tasks=False`. This archive is separate from the binary rankings. Keep the same submission directory name, attribution and original date when rerunning an existing entry. Use the same 14 task files and recordings for each evaluated split. Tasks with only two labels stay binary.

Set `"binary_tasks": false` and `"metric": "macro_ovr_auroc"` in both metadata and each task file. Report the unweighted mean of the per-class one-vs-rest AUROCs. Include `val_roc_auc`, `val_accuracy`, `test_roc_auc` and `test_accuracy` for each fold. Run `python -m pytest tests/test_submission_format.py` to check the archive.

## Train/Val/Test Splits

To submit to the Neuroprobe leaderboard, you MUST use the exact train/val/test splits that are provided by the Neuroprobe package:
```python
from neuroprobe import BrainTreebankSubject
from neuroprobe.config import NEUROPROBE_LITE_ELECTRODES
subject = BrainTreebankSubject(subject_id=1, cache=True)
subject.set_electrode_subset(NEUROPROBE_LITE_ELECTRODES[subject.subject_identifier])

# options: generate_splits_within_session, generate_splits_cross_session, generate_splits_cross_subject
from neuroprobe import generate_splits_cross_session
splits = generate_splits_cross_session(test_subject=subject, test_trial_id=2, 
                                       eval_name="gpt2_surprisal", output_indices=False)
print(splits[0].keys())
```
Each fold includes `train_dataset`, `val_dataset`, `test_dataset` and `temporal_split`.

## Pretraining guidelines
For the validity of the evaluation on Neuroprobe, **no models can be pretrained on the same data that underlies the Neuroprobe evaluation**. So, the following sessions are off-limits, with pretraining on them NOT allowed:
- Subject 1: Trials 1, 2
- Subject 2: Trials 0, 4
- Subject 3: Trials 0, 1
- Subject 4: Trials 0, 1
- Subject 7: Trials 0, 1
- Subject 10: Trials 0, 1

To be explicit, here are the subjects and trials from the BrainTreebank that pretraining is allowed on (btbankX_Y means brain treebank subject X trial Y):
```
btbank1_0,btbank2_1,btbank2_2,btbank2_3,btbank2_5,btbank2_6,btbank3_2,btbank4_2,btbank5_0,btbank6_0,btbank6_1,btbank6_4,btbank8_0,btbank9_0
```
Note that the recording session list above does not contain any trials of subjects 10 or 7. That is because Neuroprobe contains 2 trials per subject, and in the Braintreebank dataset subjects 7 and 10 only contain two trials. So, we also created the "partial" sessions for subjects 10 and 7, which are taken from the same trials as Neuroprobe but during the times that do not intersect with Neuroprobe indices. Reserachers are allowed to use the following special subject/trials for pretraining:
```
btbank7_100,btbank7_101,btbank7_102,btbank10_100,btbank10_101
```
There's total around ~20 minutes for subject 7 and 10 each in those extra sessions.
Please see these session parts uploaded [here (Google Drive link)](https://drive.google.com/drive/u/0/folders/1eUXKD-Nf0S5bUEVLo_boYxAxvXDRy9q9).
The files in the link above ideally should be fine to just drop into the braintreebank folder, as they follow the same h5 format as the other trials.

## Formatting results
For each submitted split, include all binary Lite tasks and test recordings for your board. Report `test_roc_auc` in the 0–1 second window for every fold. Within-Session has two folds per recording. Cross-Session and Cross-Subject each have one. Each board averages fold AUROCs per task, then averages its task means.

The evaluation results are aggregated per task, in files named `population_TASKNAME.json`. Those JSON files must be structured like below:
```python
{
    "model_name": "Linear Regression",           # Name of the model
    "description": "Linear Regression model",    # Brief description of the model
    "author": "John Doe",                        # Name of the submitting author to the leaderboard
    "organization": "MIT",                       # Organization associated with the model (can be an individual). Ideally, a short abbreviation.
    "organization_url": "https://mit.edu",       # URL of the organization
    "timestamp": 0,                              # Timestamp associated with the result.

    "evaluation_results": {
        "btbank1_1": {                           # 
            "population": {
                "one_second_after_onset": {
                    "time_bin_start": 0.0,
                    "time_bin_end": 1.0,
                    "folds": [                   # In case of Cross-Session and Cross-Subject splits, this will be just one fold. For Within-Session, there will be two folds.
                        {"train_accuracy": 0.5, "train_roc_auc": 0.6, "test_accuracy": 0.5, "test_roc_auc": 0.6}
                    ]
                }
            }
        },
        "btbank1_2": { [...] }
    }
}
```
Use these v0.2 keys for `TASKNAME`. For v0.1, replace `delta_frame_brightness` with both `frame_brightness` and `local_flow`.
```python
neuroprobe.config.NEUROPROBE_TASKS_MAPPING = {
    'onset': 'Sentence Onset',
    'speech': 'Speech',
    'volume': 'Volume', 
    'delta_volume': 'Delta Volume',
    'pitch': 'Voice Pitch',

    'word_index': 'Word Position',
    'word_gap': 'Inter-word Gap',
    'gpt2_surprisal': 'GPT-2 Surprisal',
    'word_head_pos': 'Head Word Position',
    'word_part_speech': 'Part of Speech',

    'word_length': 'Word Length',
    'global_flow': 'Global Optical Flow',
    'delta_frame_brightness': 'Delta Frame Brightness',
    'face_num': 'Number of Faces',
}
```

## Submission guidelines
For evaluations repeated by the Neuroprobe team, keep the original author, organization and URL. Add `"neuroprobe_rerun": true` to `metadata.json` to show “(Neuroprobe re-run)” beside the organization. The team running the new evaluation supplies its own attestation.

Submit a pull request with the following contents in your model directory:
- One or more of `Within-Session/`, `Cross-Session/` and `Cross-Subject/`, each containing the task files described above.
- A file `metadata.json`, with the following structure:
```python
{
    "neuroprobe_version": "0.2.0.dev14",         # Replace with the version used for evaluation.
    "model_name": "Linear Regression",           # Name of the model
    "description": "Linear Regression model",    # Brief description of the model
    "author": "John Doe",                        # Name of the submitting author to the leaderboard
    "organization": "MIT",                       # Organization associated with the model (can be an individual). Ideally, a short abbreviation.
    "organization_url": "https://mit.edu",       # URL of the organization
    "logo_url": "https://mit.edu/logo.jpg",      # Optionally, a URL to the logo of the organization, which may be displayed on the leaderboard entry.
    "timestamp": 0                               # Timestamp associated with the submission.
}
```
- A file `PUBLICATION.bib`, which contains a bibtex entry containing the citation to the publication associated with the model. The publication must describe in detail, or ideally provide code, how to reproduce the reported evaluation results on Neuroprobe. NOTE: this is required to ensure transparency of submissions.
- A file `ATTESTATION.txt`, with the following attestation:
```txt
I attest that the training and test splits of Neuroprobe were respected and taken from the `neuroprobe/train_test_splits.py` function.
SIGN **Full Name Of Submitting Author**

I attest that the submitted model was not pretrained on any data that intersects with any data of Neuroprobe.
SIGN **Full Name Of Submitting Author**
[If the data intersects, please explain here]
```

Run `python -m pytest tests/test_submission_format.py tests/test_website.py` from the repository root before submitting. To preview the boards locally, run `python website/parse_leaderboard_results.py` and open `website/index.html`. Only submit your model directory. The site rebuilds automatically after submission changes reach main.
