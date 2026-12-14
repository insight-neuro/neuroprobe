import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

import neuroprobe.braintreebank_subject as subject_module
from examples import eval_utils


@pytest.mark.parametrize(
    "example,regime,task",
    [
        ("eval_population", "CrossSession", "speech"),
        ("eval_population", "CrossSubject", "speech"),
        ("eval_population", "CrossSubject", "face_num"),
        ("eval_single_electrode", "CrossSession", "speech"),
    ],
)
def test_cross_examples_validate_on_early_windows_only(
    cross_subjects, tmp_path, monkeypatch, example, regime, task
):
    examples = Path(__file__).resolve().parents[1] / "examples"
    monkeypatch.setitem(sys.modules, "eval_utils", eval_utils)
    monkeypatch.setattr(
        subject_module,
        "BrainTreebankSubject",
        lambda sid, **kwargs: cross_subjects[sid],
    )
    for subject in cross_subjects.values():
        subject.localization_data["DesikanKilliany"] = "region"

    scored = []

    class SmallMLP(eval_utils.MLPClassifier):
        def fit(self, X, y, X_val, y_val):
            self.max_iter = 1
            self.hidden_dims = []
            self.device = "cpu"
            self.validation_samples = X_val[:, 0].copy()
            return super().fit(X, y, X_val, y_val)

        def score(self, X, y):
            scored.append((self.validation_samples, X[:, 0].copy()))
            return super().score(X, y)

    monkeypatch.setattr(eval_utils, "MLPClassifier", SmallMLP)
    single = example == "eval_single_electrode"
    arguments = [
        example,
        "--subject_id",
        "1",
        "--trial_id",
        "1",
        "--eval_name",
        task,
        "--binary_tasks",
        str(task == "speech"),
        "--split_type",
        regime,
        "--classifier_type",
        "mlp",
        "--only_1second",
        "--temporal-gap-s",
        "2",
        "--temporal-context-width-s",
        "3",
        "--split-seed",
        "17",
        "--preprocess.type",
        "none",
        "--save_dir",
        str(tmp_path),
    ]
    if single:
        arguments.extend(["--lite", "--electrodes", "A1"])
    monkeypatch.setattr(sys, "argv", arguments)
    runpy.run_path(str(examples / f"{example}.py"), run_name="__main__")
    # The fixture signal increases with recording time. A train-fitted scaler
    # preserves that order, so no test row can be used for early stopping.
    validation, test = scored[-1]
    assert validation.max() < test.min()
    (path,) = tmp_path.glob(f"mlp_*{regime}*/*_btbank1_1_{task}.json")
    output = json.loads(path.read_text())["evaluation_results"]["btbank1_1"]
    scores = output["electrode"]["A1"] if single else output["population"]
    (fold,) = scores["one_second_after_onset"]["folds"]
    assert np.isfinite(fold["test_roc_auc"])
    meta = fold["temporal_split"]
    assert meta["balance_seed"] == 17
    assert meta["context_width_s"] == 3
    assert meta["blocks_samples"] == {
        "val": [0, 49 * 2048],
        "test": [51 * 2048, 100 * 2048],
    }
