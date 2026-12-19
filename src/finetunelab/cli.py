"""Command line interface.

  python -m finetunelab run [--seed 42] [--rank 8]
  python -m finetunelab predict "my parcel never arrived"
"""

from __future__ import annotations

import argparse

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import CLASSES, generate_dataset, stratified_split
from .experiment import LABEL_TO_IDX, run_experiment
from .models import SoftmaxClassifier


def _run(args: argparse.Namespace) -> int:
    results = run_experiment(seed=args.seed, n=args.n, rank=args.rank)
    print(f"Dataset: {results['dataset']['n_total']} examples, "
          f"test {results['dataset']['n_test']}, TF-IDF dim {results['features']['dim']}")
    print()
    print(f"{'model':<16} {'accuracy':>9} {'macro-F1':>9} {'params':>10}")
    for name, m in results["models"].items():
        print(f"{name:<16} {m['accuracy']:>9.4f} {m['macro_f1']:>9.4f} "
              f"{m['trainable_params']:>10,}")
    ea = results["error_analysis"]
    print()
    print(f"numpy_full errors: {ea['n_errors']} "
          f"(see error_analysis.md for every misclassified example)")
    print("Wrote results.json, RESULTS.md, curves.csv, curves.svg, curves.png, error_analysis.md")
    return 0


def _predict(args: argparse.Namespace) -> int:
    examples = generate_dataset(n=1500, seed=args.seed)
    train, val, _ = stratified_split(examples, seed=args.seed)
    vectorizer = TfidfVectorizer(lowercase=True, sublinear_tf=True,
                                 ngram_range=(1, 2), max_features=4000, norm="l2")
    X_train = vectorizer.fit_transform([e.text for e in train]).toarray()
    X_val = vectorizer.transform([e.text for e in val]).toarray()
    y_train = np.array([LABEL_TO_IDX[e.label] for e in train])
    y_val = np.array([LABEL_TO_IDX[e.label] for e in val])
    model = SoftmaxClassifier(n_classes=len(CLASSES), seed=args.seed)
    model.fit(X_train, y_train, X_val, y_val)
    probs = model.predict_proba(vectorizer.transform([args.text]).toarray())[0]
    order = np.argsort(-probs)
    print(f"Text: {args.text}")
    for i in order[:3]:
        print(f"  {CLASSES[i]:<16} {probs[i]:.3f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="finetunelab")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="run the full experiment and write artifacts")
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--n", type=int, default=1500)
    p_run.add_argument("--rank", type=int, default=3)
    p_run.set_defaults(func=_run)

    p_pred = sub.add_parser("predict", help="classify one ticket with the numpy model")
    p_pred.add_argument("text")
    p_pred.add_argument("--seed", type=int, default=42)
    p_pred.set_defaults(func=_predict)

    args = parser.parse_args(argv)
    return args.func(args)
