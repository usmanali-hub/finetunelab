"""Classification metrics, implemented directly (no black box)."""

from __future__ import annotations


def accuracy(y_true: list[int], y_pred: list[int]) -> float:
    if not y_true:
        return 0.0
    return sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)


def confusion_matrix(y_true: list[int], y_pred: list[int], n_classes: int) -> list[list[int]]:
    cm = [[0] * n_classes for _ in range(n_classes)]
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1
    return cm


def per_class_prf(cm: list[list[int]]) -> list[dict]:
    """Precision, recall, F1, support per class from a confusion matrix."""
    n = len(cm)
    out = []
    for c in range(n):
        tp = cm[c][c]
        support = sum(cm[c])
        predicted = sum(cm[r][c] for r in range(n))
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        out.append(
            {"precision": precision, "recall": recall, "f1": f1, "support": support}
        )
    return out


def macro_f1(y_true: list[int], y_pred: list[int], n_classes: int) -> float:
    cm = confusion_matrix(y_true, y_pred, n_classes)
    prf = per_class_prf(cm)
    return sum(d["f1"] for d in prf) / n_classes


def evaluate(y_true: list[int], y_pred: list[int], n_classes: int) -> dict:
    cm = confusion_matrix(y_true, y_pred, n_classes)
    return {
        "accuracy": accuracy(y_true, y_pred),
        "macro_f1": macro_f1(y_true, y_pred, n_classes),
        "confusion_matrix": cm,
        "per_class": per_class_prf(cm),
    }
