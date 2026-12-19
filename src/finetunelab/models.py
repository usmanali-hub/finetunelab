"""Models: majority baseline, sklearn logistic regression, and two
transparent numpy training loops.

- ``SoftmaxClassifier``: full fine-tune. A linear softmax head on
  TF-IDF features, trained with Adam, minibatches, cosine LR decay,
  L2 regularization, and early stopping on validation loss. Every
  parameter is updated.
- ``LoRAClassifier``: adapter fine-tune. The base weight matrix W0 is
  briefly trained (3 epochs) and then frozen; only a low-rank update
  ``B @ A`` (rank r) plus the bias are trained. Trainable parameters
  drop from ``d*C + C`` to ``r*d + C*r + C``.

"Fine-tune" here means gradient training of a classifier on task data.
The base is a TF-IDF linear model, not a pretrained transformer; the
README states the limits of that analogy plainly. What transfers is
the training discipline: curves, early stopping, LR schedule, adapter
parameter accounting, and error analysis.
"""

from __future__ import annotations

import copy
import math

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(probs: np.ndarray, y: np.ndarray) -> float:
    n = len(y)
    return float(-np.log(np.clip(probs[np.arange(n), y], 1e-12, 1.0)).mean())


class Adam:
    def __init__(self, params: dict[str, np.ndarray], lr: float = 0.05,
                 beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.lr = lr
        self.t = 0

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        self.t += 1
        for k in params:
            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * grads[k]
            self.v[k] = self.beta2 * self.v[k] + (1 - self.beta2) * grads[k] ** 2
            m_hat = self.m[k] / (1 - self.beta1 ** self.t)
            v_hat = self.v[k] / (1 - self.beta2 ** self.t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def cosine_lr(epoch: int, total_epochs: int, lr0: float, lr_min_ratio: float = 0.1) -> float:
    """Cosine decay from lr0 to lr0*lr_min_ratio over total_epochs."""
    frac = min(epoch / max(total_epochs, 1), 1.0)
    return lr0 * (lr_min_ratio + (1 - lr_min_ratio) * 0.5 * (1 + math.cos(math.pi * frac)))


class _Trainer:
    """Shared training loop: minibatch Adam, cosine LR, early stopping."""

    def _train_loop(self, X, y, Xv, yv, max_epochs, patience, lr0,
                    batch_size, l2, seed, params_fn, grads_fn, predict_fn):
        rng = np.random.default_rng(seed)
        params = params_fn()
        opt = Adam(params, lr=lr0)
        n = len(y)
        history = []
        best_val = math.inf
        best_params = copy.deepcopy(params)
        best_epoch = -1
        bad = 0
        for epoch in range(max_epochs):
            opt.lr = cosine_lr(epoch, max_epochs, lr0)
            order = rng.permutation(n)
            for i in range(0, n, batch_size):
                idx = order[i : i + batch_size]
                grads = grads_fn(params, X[idx], y[idx], l2)
                opt.step(params, grads)
            train_probs = predict_fn(params, X)
            val_probs = predict_fn(params, Xv)
            row = {
                "epoch": epoch + 1,
                "lr": opt.lr,
                "train_loss": cross_entropy(train_probs, y),
                "train_acc": float((train_probs.argmax(1) == y).mean()),
                "val_loss": cross_entropy(val_probs, yv),
                "val_acc": float((val_probs.argmax(1) == yv).mean()),
            }
            history.append(row)
            if row["val_loss"] < best_val - 1e-6:
                best_val = row["val_loss"]
                best_params = copy.deepcopy(params)
                best_epoch = epoch + 1
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break
        return best_params, history, best_epoch


class SoftmaxClassifier(_Trainer):
    """Full fine-tune: every parameter of W (d x C) and b (C) trains."""

    def __init__(self, n_classes: int, seed: int = 42):
        self.n_classes = n_classes
        self.seed = seed
        self.W: np.ndarray | None = None
        self.b: np.ndarray | None = None
        self.history: list[dict] = []
        self.best_epoch: int | None = None

    def trainable_params(self) -> int:
        assert self.W is not None
        return int(self.W.size + self.b.size)

    def fit(self, X, y, Xv, yv, max_epochs=60, patience=6, lr0=0.05,
            batch_size=64, l2=1e-3, init_W=None, init_b=None, fixed_epochs=None):
        d = X.shape[1]
        rng = np.random.default_rng(self.seed)

        def params_fn():
            W = init_W.copy() if init_W is not None else rng.normal(0, 0.01, (d, self.n_classes))
            b = init_b.copy() if init_b is not None else np.zeros(self.n_classes)
            return {"W": W, "b": b}

        def grads_fn(params, Xb, yb, l2_):
            probs = softmax(Xb @ params["W"] + params["b"])
            probs[np.arange(len(yb)), yb] -= 1.0
            probs /= len(yb)
            return {"W": Xb.T @ probs + l2_ * params["W"], "b": probs.sum(axis=0)}

        def predict_fn(params, Xq):
            return softmax(Xq @ params["W"] + params["b"])

        epochs = fixed_epochs if fixed_epochs is not None else max_epochs
        pat = epochs + 1 if fixed_epochs is not None else patience
        best, self.history, self.best_epoch = self._train_loop(
            X, y, Xv, yv, epochs, pat, lr0, batch_size, l2, self.seed,
            params_fn, grads_fn, predict_fn,
        )
        self.W, self.b = best["W"], best["b"]
        return self

    def predict_proba(self, X) -> np.ndarray:
        assert self.W is not None
        return softmax(X @ self.W + self.b)

    def predict(self, X) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)


class LoRAClassifier(_Trainer):
    """Adapter fine-tune: W = W0 + A @ B, only A, B, and b train.

    W has shape (d, C) because logits are X @ W, so the low-rank update
    is A (d x r) times B (r x C). W0 is frozen. Following LoRA, A starts
    random Gaussian and B starts at zero, so the adapter's initial
    contribution is exactly zero and training begins from the base
    model's predictions. Note the parameter saving needs r < C: with
    C=6 classes, rank 8 would train *more* parameters than the full
    model, so this lab uses rank 3 by default.
    """

    def __init__(self, W0: np.ndarray, b0: np.ndarray, rank: int = 3, seed: int = 42):
        self.W0 = W0.copy()
        self.b0 = b0.copy()
        self.rank = rank
        self.seed = seed
        self.n_classes = W0.shape[1]
        self.A: np.ndarray | None = None
        self.B: np.ndarray | None = None
        self.b: np.ndarray | None = None
        self.history: list[dict] = []
        self.best_epoch: int | None = None

    def trainable_params(self) -> int:
        d, c = self.W0.shape
        return int(self.rank * d + c * self.rank + c)

    def full_params(self) -> int:
        return int(self.W0.size + self.b0.size)

    def effective_W(self) -> np.ndarray:
        assert self.A is not None
        return self.W0 + self.A @ self.B

    def fit(self, X, y, Xv, yv, max_epochs=60, patience=6, lr0=0.05,
            batch_size=64, l2=1e-3):
        d = self.W0.shape[0]
        rng = np.random.default_rng(self.seed)

        def params_fn():
            return {
                "A": rng.normal(0, 0.01, (d, self.rank)),
                "B": np.zeros((self.rank, self.n_classes)),
                "b": self.b0.copy(),
            }

        def grads_fn(params, Xb, yb, l2_):
            W = self.W0 + params["A"] @ params["B"]
            probs = softmax(Xb @ W + params["b"])
            probs[np.arange(len(yb)), yb] -= 1.0
            probs /= len(yb)
            gW = Xb.T @ probs
            return {
                "A": gW @ params["B"].T + l2_ * params["A"],
                "B": params["A"].T @ gW + l2_ * params["B"],
                "b": probs.sum(axis=0),
            }

        def predict_fn(params, Xq):
            return softmax(Xq @ (self.W0 + params["A"] @ params["B"]) + params["b"])

        best, self.history, self.best_epoch = self._train_loop(
            X, y, Xv, yv, max_epochs, patience, lr0, batch_size, l2, self.seed,
            params_fn, grads_fn, predict_fn,
        )
        self.A, self.B, self.b = best["A"], best["B"], best["b"]
        return self

    def predict_proba(self, X) -> np.ndarray:
        assert self.A is not None
        return softmax(X @ self.effective_W() + self.b)

    def predict(self, X) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)


class MajorityBaseline:
    def __init__(self):
        self.majority: int | None = None

    def fit(self, y: np.ndarray) -> "MajorityBaseline":
        self.majority = int(np.bincount(y).argmax())
        return self

    def predict(self, X) -> np.ndarray:
        assert self.majority is not None
        return np.full(len(X), self.majority, dtype=int)
