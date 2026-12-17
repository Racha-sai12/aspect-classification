from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from aspect_classification.data import ASPECT_LABELS, load_aspect_dataset
from aspect_classification.metrics import compute_aspect_metrics
from aspect_classification.splitting import load_split


def preprocess(text: str) -> str:
    import re

    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-zà-ÿ0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def threshold_grid(y_true, scores):
    best_threshold = 0.5
    best_f1 = -1.0
    best_metrics = None
    grid = []
    for threshold in np.arange(0.10, 0.91, 0.05):
        threshold = round(float(threshold), 2)
        pred = (scores >= threshold).astype(int)
        metrics = compute_aspect_metrics(y_true, pred)
        grid.append({"threshold": threshold, **metrics})
        if metrics["macro_f1"] > best_f1:
            best_threshold = threshold
            best_f1 = metrics["macro_f1"]
            best_metrics = metrics
    return best_threshold, best_metrics, grid


def estimator(family: str):
    if family == "svc":
        return SVC(C=1.0, kernel="sigmoid", degree=3, gamma=1, probability=True, random_state=42)
    if family == "knn":
        return KNeighborsClassifier(n_neighbors=26, metric="euclidean")
    if family == "mlp":
        return MLPClassifier(random_state=42)
    raise ValueError(f"Unknown family: {family}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=("svc", "knn", "mlp"), required=True)
    parser.add_argument("--input", default="data/raw/Dataset_full.csv")
    parser.add_argument("--split-id", default="full-corpus-seed42")
    parser.add_argument("--splits-dir", default="data/processed/splits")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()

    comments, _ = load_aspect_dataset(args.input)
    split = load_split(args.split_id, args.splits_dir)

    def partition(name):
        ids = {comment_id for comment_id, assigned in split.assignments.items() if assigned == name}
        return [comment for comment in comments if comment.comment_id in ids]

    train = partition("train")
    val = partition("validation")
    test = partition("test")

    vectorizer = TfidfVectorizer(
        sublinear_tf=True,
        ngram_range=(1, 2),
        min_df=5,
        max_df=0.7,
        norm="l2",
    )
    train_text = [preprocess(comment.text) for comment in train]
    x_train = vectorizer.fit_transform(train_text)
    x_val = vectorizer.transform([preprocess(comment.text) for comment in val])
    x_test = vectorizer.transform([preprocess(comment.text) for comment in test])
    y_train = np.asarray([comment.labels for comment in train])
    y_val = np.asarray([comment.labels for comment in val])
    y_test = np.asarray([comment.labels for comment in test])

    val_scores = np.zeros_like(y_val, dtype=float)
    test_scores = np.zeros_like(y_test, dtype=float)
    for i, name in enumerate(ASPECT_LABELS):
        model = estimator(args.family)
        model.fit(x_train, y_train[:, i])
        if hasattr(model, "predict_proba"):
            val_scores[:, i] = model.predict_proba(x_val)[:, list(model.classes_).index(1)]
            test_scores[:, i] = model.predict_proba(x_test)[:, list(model.classes_).index(1)]
        else:
            val_scores[:, i] = model.predict(x_val)
            test_scores[:, i] = model.predict(x_test)

    threshold, val_metrics, grid = threshold_grid(y_val, val_scores)
    test_metrics = compute_aspect_metrics(y_test, (test_scores >= threshold).astype(int))

    run_id = args.run_id or f"aspect_legacy_style_{args.family}"
    run_dir = Path("experiments/runs") / run_id
    if run_dir.exists():
        raise SystemExit(f"{run_dir} already exists")
    run_dir.mkdir()
    payload = {
        "family": args.family,
        "dataset_path": args.input,
        "split_id": args.split_id,
        "split_seed": split.seed,
        "split_dataset_version": split.dataset_version,
        "split_sizes": {"train": len(train), "validation": len(val), "test": len(test)},
        "labels": list(ASPECT_LABELS),
        "selected_threshold": threshold,
        "validation": val_metrics,
        "test": test_metrics,
        "threshold_grid": grid,
    }
    (run_dir / "result.json").write_text(json.dumps(payload, indent=2))
    (run_dir / "status.json").write_text(json.dumps({"status": "succeeded"}, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
