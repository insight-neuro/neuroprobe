# Submitting to the Neuroprobe Leaderboard

This document describes the steps which you must follow to submit your results to the public Neuroprobe leaderboard at [https://neuroprobe.dev](https://neuroprobe.dev). 

To get a sense of how to use Neuroprobe to evaluate your models, please check out the `quickstart.ipynb` notebook at [examples/quickstart.ipynb](https://github.com/azaho/neuroprobe/blob/main/examples/quickstart.ipynb).
For more advanced examples, please see the rest of the [examples/](https://github.com/azaho/neuroprobe/blob/main/examples/) directory!

## Benchmark version

Put each new v0.2 submission in `leaderboard/v0.2/MODELNAME_AUTHORFIRSTNAME_AUTHORLASTNAME_DAY_MONTH_YEAR/`.
In `metadata.json`, record the exact `neuroprobe_version` from the **evaluation environment**.
Run `python -c "from importlib.metadata import version; print(version('neuroprobe'))"` for an installed package, or check `neuroprobe.__version__` in the source checkout.
The v0.2 board accepts 0.2.x releases and compatible development builds 0.2.0.dev11 through dev14. Use the current splits, Lite electrodes and MNI coordinates. Reuse earlier outputs only if the inputs are unchanged for that model.

Historical v0.1 entries remain directly under `leaderboard/` with their original 15 tasks. Missing package versions there mean the patch release is unknown. The website opens on v0.1 and links directly to [v0.2](https://neuroprobe.dev/?version=v0.2). Each board ranks its submissions independently.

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
For each submitted split, include all 14 binary Lite tasks and all 12 recordings listed above, including subject 2 for Cross-Subject. Report `test_roc_auc` in the 0–1 second window for every fold. Within-Session has two folds per recording (336 scores). Cross-Session and Cross-Subject each have one (168 scores). The leaderboard averages fold AUROCs per task, then averages the 14 task means.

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
The `TASKNAME` come from the following list of tasks from the Neuroprobe config file (use the keys on the left as the `TASKNAME`):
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
