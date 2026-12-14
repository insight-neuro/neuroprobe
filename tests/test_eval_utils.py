import numpy as np
import pytest
import torch

from examples.eval_utils import MLPClassifier, remove_line_noise


def test_line_noise_tensor_output_matches_numpy_filter():
    values = np.random.default_rng(42).normal(size=(2, 2048)).astype(np.float32)
    expected = remove_line_noise(values)
    actual = remove_line_noise(torch.from_numpy(values))
    assert isinstance(actual, torch.Tensor)
    np.testing.assert_array_equal(actual.numpy(), expected)


@pytest.mark.parametrize("n_classes", [2, 3])
def test_mlp_scores_all_classes_and_can_fit_without_validation(n_classes):
    from sklearn.metrics import roc_auc_score

    x = np.repeat(np.eye(n_classes, dtype=np.float32), 4, axis=0)
    y = np.repeat(np.arange(n_classes), 4)
    model = MLPClassifier(hidden_dims=[], max_iter=2, batch_size=4)
    model.device = "cpu"
    with pytest.raises(ValueError, match="together"):
        model.fit(x, y, X_val=x)
    model.fit(x, y)
    assert np.isfinite(model.predict_proba(x)).all()
    model.fit(x, y, X_val=x, y_val=y)
    probs = model.predict_proba(x)
    expected = np.mean(
        [roc_auc_score(y == label, probs[:, label]) for label in range(n_classes)]
    )
    assert model.score_auroc(x, y) == pytest.approx(expected)
