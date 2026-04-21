from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_metrics_from_scores(labels: np.ndarray, scores: np.ndarray, threshold: float, prefix: str = "") -> dict[str, Any]:
    predictions = (scores >= threshold).astype(int)
    accuracy = accuracy_score(labels, predictions)
    precision = precision_score(labels, predictions, zero_division=0)
    recall = recall_score(labels, predictions, zero_division=0)
    f1 = f1_score(labels, predictions, zero_division=0)
    try:
        auc = roc_auc_score(labels, scores)
    except ValueError:
        auc = float("nan")
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    fpr = fp / max(fp + tn, 1)
    key = f"{prefix}_" if prefix else ""
    return {
        f"{key}accuracy": float(accuracy),
        f"{key}precision": float(precision),
        f"{key}recall": float(recall),
        f"{key}f1": float(f1),
        f"{key}auc": float(auc),
        f"{key}false_positive_rate": float(fpr),
        f"{key}tn": int(tn),
        f"{key}fp": int(fp),
        f"{key}fn": int(fn),
        f"{key}tp": int(tp),
        f"{key}confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def compute_curve_points(labels: np.ndarray, scores: np.ndarray) -> dict[str, np.ndarray]:
    fpr, tpr, _ = roc_curve(labels, scores)
    precision, recall, _ = precision_recall_curve(labels, scores)
    return {"roc_fpr": fpr, "roc_tpr": tpr, "pr_precision": precision, "pr_recall": recall}

