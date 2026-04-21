from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score


def calibrate_threshold(
    scores: np.ndarray,
    labels: np.ndarray,
    quantile: float = 0.99,
    strategy: str = "best_f1",
) -> float:
    normal_scores = scores[labels == 0]
    if normal_scores.size == 0:
        normal_scores = scores
    quantile_threshold = float(np.quantile(normal_scores, quantile))
    if strategy != "best_f1" or len(np.unique(labels)) < 2:
        return quantile_threshold
    candidates = np.unique(np.concatenate([scores, [quantile_threshold]]))
    best_threshold = quantile_threshold
    best_f1 = -1.0
    for threshold in candidates:
        predictions = (scores >= threshold).astype(int)
        metric = f1_score(labels, predictions, zero_division=0)
        if metric > best_f1:
            best_f1 = metric
            best_threshold = float(threshold)
    return best_threshold

