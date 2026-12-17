from __future__ import annotations

import numpy as np
from sklearn.metrics import hamming_loss, precision_recall_fscore_support

from aspect_classification.data import ASPECT_LABELS


def compute_aspect_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape != y_pred.shape or y_true.ndim != 2 or y_true.shape[1] != len(ASPECT_LABELS):
        raise ValueError("y_true/y_pred must be 2-D binary matrices with one column per Aspect label")

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    per_label = {
        name: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
        }
        for i, name in enumerate(ASPECT_LABELS)
    }
    loss = float(hamming_loss(y_true, y_pred))
    return {
        "per_label": per_label,
        "macro_f1": float(np.mean([value["f1"] for value in per_label.values()])),
        "hamming_score": 1.0 - loss,
        "hamming_loss": loss,
    }
