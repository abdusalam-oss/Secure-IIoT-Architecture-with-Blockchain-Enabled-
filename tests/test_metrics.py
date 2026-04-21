from __future__ import annotations

import numpy as np

from src.evaluation.metrics import compute_metrics_from_scores


def test_metrics_values() -> None:
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    metrics = compute_metrics_from_scores(labels, scores, threshold=0.5)
    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0

