"""Full experiment: data → features → four models → artifacts.

Artifacts written to the repo root:
- results.json       metrics, parameter counts, error groups (machine-readable)
- RESULTS.md         human-readable summary
- curves.csv         per-epoch train/val loss+accuracy for both numpy models
- curves.svg         loss and accuracy curves (matplotlib; SVG so it stays text in git)
- curves.png         same plot as PNG, regenerated locally
- error_analysis.md  confusion matrix + grouped misclassified test examples
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .data import CLASSES, Example, generate_dataset, stratified_split, word_count
from .metrics import evaluate
from .models import LoRAClassifier, MajorityBaseline, SoftmaxClassifier

REPO_ROOT = Path(__file__).resolve().parents[2]
LABEL_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def _encode(examples: list[Example]) -> np.ndarray:
    return np.array([LABEL_TO_IDX[e.label] for e in examples])


def run_experiment(seed: int = 42, n: int = 1500, rank: int = 3,
                   out_dir: Path = REPO_ROOT) -> dict:
    examples = generate_dataset(n=n, seed=seed)
    train, val, test = stratified_split(examples, seed=seed)
    y_train, y_val, y_test = _encode(train), _encode(val), _encode(test)

    vectorizer = TfidfVectorizer(
        lowercase=True, sublinear_tf=True, ngram_range=(1, 2),
        max_features=4000, norm="l2",
    )
    X_train = vectorizer.fit_transform([e.text for e in train]).toarray().astype(np.float64)
    X_val = vectorizer.transform([e.text for e in val]).toarray().astype(np.float64)
    X_test = vectorizer.transform([e.text for e in test]).toarray().astype(np.float64)
    d = X_train.shape[1]
    C = len(CLASSES)

    models: dict[str, dict] = {}

    majority = MajorityBaseline().fit(y_train)
    models["majority"] = {"pred": majority.predict(X_test), "trainable_params": 0}

    try:
        # sklearn >= 1.10 spells inverse regularization as alpha = 1/C.
        sklearn_lr = LogisticRegression(alpha=0.5, max_iter=1000, random_state=seed)
    except TypeError:
        sklearn_lr = LogisticRegression(C=2.0, max_iter=1000, random_state=seed)
    sklearn_lr.fit(X_train, y_train)
    models["sklearn_logreg"] = {
        "pred": sklearn_lr.predict(X_test),
        "trainable_params": int(d * C + C),
    }

    full = SoftmaxClassifier(n_classes=C, seed=seed)
    full.fit(X_train, y_train, X_val, y_val)
    models["numpy_full"] = {"pred": full.predict(X_test), "trainable_params": full.trainable_params()}

    # Adapter base: briefly trained (1 epoch), then frozen. One epoch
    # leaves the base visibly weaker than the full model, so the
    # adapter has real work to do; the base's own test accuracy is
    # recorded so the adapter's contribution is measurable.
    base = SoftmaxClassifier(n_classes=C, seed=seed)
    base.fit(X_train, y_train, X_val, y_val, fixed_epochs=1)
    base_test_acc = float((base.predict(X_test) == y_test).mean())
    adapter = LoRAClassifier(base.W, base.b, rank=rank, seed=seed)
    adapter.fit(X_train, y_train, X_val, y_val)
    models["numpy_lora"] = {"pred": adapter.predict(X_test), "trainable_params": adapter.trainable_params()}

    results: dict = {
        "seed": seed,
        "dataset": {
            "n_total": len(examples),
            "n_train": len(train),
            "n_val": len(val),
            "n_test": len(test),
            "classes": CLASSES,
            "kind_counts": dict(Counter(e.kind for e in examples)),
            "test_kind_counts": dict(Counter(e.kind for e in test)),
        },
        "features": {"type": "tfidf (1-2 grams, sublinear)", "dim": int(d)},
        "models": {},
        "training": {
            "numpy_full": {"best_epoch": full.best_epoch, "epochs_run": len(full.history)},
            "numpy_lora": {"best_epoch": adapter.best_epoch, "epochs_run": len(adapter.history),
                           "rank": rank, "base_epochs": 1, "base_test_accuracy": base_test_acc},
        },
    }
    for name, m in models.items():
        ev = evaluate(y_test.tolist(), m["pred"].tolist(), C)
        results["models"][name] = {
            "accuracy": ev["accuracy"],
            "macro_f1": ev["macro_f1"],
            "trainable_params": m["trainable_params"],
            "confusion_matrix": ev["confusion_matrix"],
            "per_class": {CLASSES[i]: ev["per_class"][i] for i in range(C)},
        }

    # Per-model error counts and pairwise disagreement: when accuracies
    # tie, *which* examples each model gets wrong is the real comparison.
    err_sets = {
        name: {i for i, (t, p) in enumerate(zip(y_test, m["pred"])) if t != p}
        for name, m in models.items()
    }
    results["model_error_counts"] = {k: len(v) for k, v in err_sets.items()}
    results["pairwise_disagreement"] = {}
    names = list(err_sets)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            results["pairwise_disagreement"][f"{a} vs {b}"] = int(
                sum(1 for x, z in zip(models[a]["pred"], models[b]["pred"]) if x != z)
            )

    # Error analysis on the full fine-tune (the model this lab is about).
    errors = []
    for ex, pred in zip(test, models["numpy_full"]["pred"]):
        if pred != LABEL_TO_IDX[ex.label]:
            errors.append({
                "text": ex.text,
                "true": ex.label,
                "predicted": CLASSES[int(pred)],
                "kind": ex.kind,
                "words": word_count(ex.text),
                "template_id": ex.template_id,
            })
    kind_err = Counter(e["kind"] for e in errors)
    kind_total = Counter(e.kind for e in test)
    pair_err = Counter((e["true"], e["predicted"]) for e in errors)
    unique_errors: dict[str, dict] = {}
    for e in errors:
        key = e["text"]
        if key in unique_errors:
            unique_errors[key]["count"] += 1
        else:
            unique_errors[key] = {**e, "count": 1}
    results["error_analysis"] = {
        "model": "numpy_full",
        "n_errors": len(errors),
        "n_unique_error_texts": len(unique_errors),
        "unique_errors": sorted(unique_errors.values(), key=lambda e: -e["count"]),
        "by_kind": {
            k: {"errors": kind_err.get(k, 0), "total": kind_total.get(k, 0),
                "error_rate": kind_err.get(k, 0) / kind_total[k] if kind_total.get(k) else 0.0}
            for k in sorted(kind_total)
        },
        "top_confusion_pairs": [
            {"true": t, "predicted": p, "count": c}
            for (t, p), c in pair_err.most_common()
        ],
        "errors": errors,
    }

    _write_artifacts(results, full, adapter, out_dir)
    return results


def _write_artifacts(results: dict, full: SoftmaxClassifier,
                     adapter: LoRAClassifier, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    _write_curves_csv(full, adapter, out_dir / "curves.csv")
    _write_curves_png(full, adapter, out_dir / "curves.png")
    _write_curves_png(full, adapter, out_dir / "curves.svg")
    (out_dir / "error_analysis.md").write_text(_format_error_analysis(results))
    (out_dir / "RESULTS.md").write_text(_format_results_md(results))


def _write_curves_csv(full: SoftmaxClassifier, adapter: LoRAClassifier, path: Path) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc"])
        for name, model in (("numpy_full", full), ("numpy_lora", adapter)):
            for row in model.history:
                w.writerow([name, row["epoch"], f"{row['lr']:.6f}",
                            f"{row['train_loss']:.6f}", f"{row['train_acc']:.6f}",
                            f"{row['val_loss']:.6f}", f"{row['val_acc']:.6f}"])


def _write_curves_png(full: SoftmaxClassifier, adapter: LoRAClassifier, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, model, color in (("full fine-tune", full, "#1f77b4"),
                               (f"LoRA adapter (r={adapter.rank})", adapter, "#d62728")):
        epochs = [r["epoch"] for r in model.history]
        axes[0].plot(epochs, [r["train_loss"] for r in model.history],
                     color=color, linestyle="--", label=f"{name} train")
        axes[0].plot(epochs, [r["val_loss"] for r in model.history],
                     color=color, label=f"{name} val")
        axes[0].axvline(model.best_epoch, color=color, alpha=0.3)
        axes[1].plot(epochs, [r["train_acc"] for r in model.history],
                     color=color, linestyle="--", label=f"{name} train")
        axes[1].plot(epochs, [r["val_acc"] for r in model.history],
                     color=color, label=f"{name} val")
        axes[1].axvline(model.best_epoch, color=color, alpha=0.3)
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("cross-entropy loss")
    axes[0].set_title("Loss (vertical line = early-stopping best epoch)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].set_title("Accuracy")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _format_results_md(results: dict) -> str:
    ds = results["dataset"]
    lines = [
        "# finetunelab results",
        "",
        f"- Dataset: {ds['n_total']} synthetic support tickets, 6 intents, seed {results['seed']}",
        f"- Splits: train {ds['n_train']} / val {ds['n_val']} / test {ds['n_test']} (stratified)",
        f"- Features: TF-IDF 1-2 grams, dim {results['features']['dim']}",
        f"- Test kinds: {ds['test_kind_counts']}",
        "",
        "| Model | Accuracy | Macro-F1 | Trainable params |",
        "| --- | --- | --- | --- |",
    ]
    for name, m in results["models"].items():
        lines.append(
            f"| {name} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | {m['trainable_params']:,} |"
        )
    tr = results["training"]
    lines += [
        "",
        f"- numpy_full: best epoch {tr['numpy_full']['best_epoch']} "
        f"of {tr['numpy_full']['epochs_run']} run (early stopping on val loss)",
        f"- numpy_lora: rank {tr['numpy_lora']['rank']}, best epoch "
        f"{tr['numpy_lora']['best_epoch']} of {tr['numpy_lora']['epochs_run']} run; "
        f"frozen base ({tr['numpy_lora']['base_epochs']} epoch) alone scored test accuracy "
        f"{tr['numpy_lora']['base_test_accuracy']:.4f}",
        "",
        "Curves: `curves.csv` / `curves.svg` (PNG regenerated locally). Errors: `error_analysis.md`.",
        "Machine-readable everything: `results.json`.",
        "",
    ]
    return "\n".join(lines)


def _format_error_analysis(results: dict) -> str:
    ea = results["error_analysis"]
    cm = results["models"]["numpy_full"]["confusion_matrix"]
    lines = [
        "# Error analysis: numpy_full on the test set",
        "",
        f"{ea['n_errors']} misclassified of {results['dataset']['n_test']} test examples "
        f"({ea['n_unique_error_texts']} unique texts; identical short texts repeat).",
        "",
        "Per-model error counts: "
        + ", ".join(f"{k} {v}" for k, v in results["model_error_counts"].items())
        + ". Pairwise prediction disagreement: "
        + ", ".join(f"{k}: {v}" for k, v in results["pairwise_disagreement"].items())
        + ".",
        "",
        "## Confusion matrix (rows = true, columns = predicted)",
        "",
        "| true \\ pred | " + " | ".join(CLASSES) + " |",
        "| --- |" + " --- |" * len(CLASSES),
    ]
    for i, row in enumerate(cm):
        lines.append(f"| {CLASSES[i]} | " + " | ".join(str(v) for v in row) + " |")
    lines += ["", "## Errors by example kind", "",
              "| Kind | Errors | Test total | Error rate |", "| --- | --- | --- | --- |"]
    for kind, d in ea["by_kind"].items():
        lines.append(f"| {kind} | {d['errors']} | {d['total']} | {d['error_rate']:.3f} |")
    lines += ["", "## Top confusion pairs", ""]
    for p in ea["top_confusion_pairs"]:
        lines.append(f"- true **{p['true']}** → predicted **{p['predicted']}**: {p['count']}")
    lines += ["", "## Every misclassified test example (unique texts)", ""]
    for e in ea["unique_errors"]:
        suffix = f" (x{e['count']})" if e["count"] > 1 else ""
        lines.append(
            f"- [{e['kind']}, {e['words']} words] \"{e['text']}\"{suffix} "
            f"— true: {e['true']}, predicted: {e['predicted']}"
        )
    lines.append("")
    return "\n".join(lines)
