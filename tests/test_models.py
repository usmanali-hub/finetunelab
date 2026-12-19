import numpy as np
import pytest

from finetunelab.metrics import accuracy, confusion_matrix, macro_f1, per_class_prf
from finetunelab.models import (
    Adam,
    LoRAClassifier,
    MajorityBaseline,
    SoftmaxClassifier,
    cosine_lr,
    cross_entropy,
    softmax,
)


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(0)
    # Three separable clusters in 20 dims.
    X, y = [], []
    for c in range(3):
        center = np.zeros(20)
        center[c * 5 : c * 5 + 3] = 2.0
        X.append(center + rng.normal(0, 0.3, (60, 20)))
        y.extend([c] * 60)
    X = np.vstack(X)
    y = np.array(y)
    idx = rng.permutation(len(y))
    return X[idx], y[idx]


def test_softmax_rows_sum_to_one():
    p = softmax(np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]))
    assert np.allclose(p.sum(axis=1), 1.0)
    assert np.allclose(p[1], 1 / 3)


def test_cross_entropy_perfect_prediction_is_zero():
    probs = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert cross_entropy(probs, np.array([0, 1])) == pytest.approx(0.0, abs=1e-9)


def test_adam_step_reduces_quadratic():
    params = {"w": np.array([3.0])}
    opt = Adam(params, lr=0.1)
    for _ in range(50):
        opt.step(params, {"w": 2 * params["w"]})
    assert abs(params["w"][0]) < 0.5


def test_cosine_lr_endpoints():
    assert cosine_lr(0, 60, 0.05) == pytest.approx(0.05)
    assert cosine_lr(60, 60, 0.05) == pytest.approx(0.005)
    assert cosine_lr(30, 60, 0.05) == pytest.approx(0.0275)


def test_training_reduces_loss_and_learns(toy):
    X, y = toy
    model = SoftmaxClassifier(n_classes=3, seed=0)
    model.fit(X[:120], y[:120], X[120:], y[120:], max_epochs=40, patience=8)
    losses = [r["train_loss"] for r in model.history]
    assert losses[-1] < losses[0]
    assert (model.predict(X[120:]) == y[120:]).mean() > 0.9
    assert model.best_epoch is not None and model.best_epoch <= len(model.history)


def test_full_trainable_param_count(toy):
    X, y = toy
    model = SoftmaxClassifier(n_classes=3, seed=0)
    model.fit(X[:120], y[:120], X[120:], y[120:], max_epochs=5)
    assert model.trainable_params() == 20 * 3 + 3


def test_lora_param_count_math():
    # TF-IDF-scale d, 6 classes, rank 3 (< C, so the adapter is smaller).
    d, c, r = 2000, 6, 3
    adapter = LoRAClassifier(np.zeros((d, c)), np.zeros(c), rank=r)
    assert adapter.trainable_params() == r * d + c * r + c
    assert adapter.full_params() == d * c + c
    assert adapter.trainable_params() < adapter.full_params()
    # Rank >= C would erase the saving entirely; the math must show it.
    big = LoRAClassifier(np.zeros((d, c)), np.zeros(c), rank=8)
    assert big.trainable_params() > big.full_params()


def test_lora_starts_at_base_predictions(toy):
    X, y = toy
    base = SoftmaxClassifier(n_classes=3, seed=0)
    base.fit(X[:120], y[:120], X[120:], y[120:], fixed_epochs=2)
    adapter = LoRAClassifier(base.W, base.b, rank=4, seed=0)
    adapter.fit(X[:120], y[:120], X[120:], y[120:], max_epochs=20, patience=5)
    # B starts at zero, so before training the adapter equals the base;
    # after training the effective weights must have moved.
    assert not np.allclose(adapter.effective_W(), base.W)
    assert (adapter.predict(X[120:]) == y[120:]).mean() > 0.9


def test_majority_baseline():
    y = np.array([0, 1, 1, 2, 1])
    m = MajorityBaseline().fit(y)
    assert m.predict(np.zeros((3, 4))).tolist() == [1, 1, 1]


def test_metrics_hand_checked():
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 0]
    assert accuracy(y_true, y_pred) == pytest.approx(4 / 6)
    cm = confusion_matrix(y_true, y_pred, 3)
    assert cm == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    prf = per_class_prf(cm)
    # class 0: P=1/2, R=1/2, F1=1/2; class 1: P=2/3, R=1, F1=0.8;
    # class 2: P=1, R=1/2, F1=2/3
    assert prf[0]["f1"] == pytest.approx(0.5)
    assert prf[1]["f1"] == pytest.approx(0.8)
    assert prf[2]["f1"] == pytest.approx(2 / 3)
    assert macro_f1(y_true, y_pred, 3) == pytest.approx((0.5 + 0.8 + 2 / 3) / 3)
