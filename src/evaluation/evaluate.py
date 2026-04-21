from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation.metrics import compute_curve_points, compute_metrics_from_scores
from src.utils.io_utils import append_row_csv, read_json, write_json


def plot_curves(labels: np.ndarray, scores: np.ndarray, output_dir: Path) -> None:
    curves = compute_curve_points(labels, scores)
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.figure()
    plt.plot(curves["roc_fpr"], curves["roc_tpr"], label="ROC")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.grid(True, alpha=0.3)
    plt.savefig(output_dir / "roc_curve.png", dpi=200, bbox_inches="tight")
    plt.close()

    plt.figure()
    plt.plot(curves["pr_recall"], curves["pr_precision"], label="PR")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.grid(True, alpha=0.3)
    plt.savefig(output_dir / "pr_curve.png", dpi=200, bbox_inches="tight")
    plt.close()


def evaluate_saved_run(run_dir: str | Path) -> dict[str, float]:
    run_dir = Path(run_dir)
    predictions = pd.read_csv(run_dir / "predictions.csv")
    metrics = read_json(run_dir / "metrics.json")
    eval_metrics = compute_metrics_from_scores(
        labels=predictions["label"].to_numpy(),
        scores=predictions["fused_score"].to_numpy(),
        threshold=float(metrics["threshold"]),
        prefix="eval",
    )
    if (run_dir / "plots").exists():
        plot_curves(predictions["label"].to_numpy(), predictions["fused_score"].to_numpy(), run_dir / "plots")
    write_json(run_dir / "evaluation_metrics.json", eval_metrics)
    append_row_csv(run_dir / "evaluation_metrics.csv", eval_metrics)
    return eval_metrics

