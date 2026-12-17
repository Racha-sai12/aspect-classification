import numpy as np

from aspect_classification.metrics import compute_aspect_metrics


def test_aspect_metrics_shape_and_all_labels():
    y_true = np.eye(6, dtype=int)
    y_pred = np.eye(6, dtype=int)

    metrics = compute_aspect_metrics(y_true, y_pred)

    assert set(metrics["per_label"]) == {
        "presentation",
        "content",
        "design",
        "general",
        "communication",
        "structure",
    }
    assert metrics["macro_f1"] == 1.0
