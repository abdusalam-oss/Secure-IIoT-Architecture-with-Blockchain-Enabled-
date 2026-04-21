from __future__ import annotations

from typing import Any

import pandas as pd

from src.evaluation.metrics import compute_metrics_from_scores
from src.models.baselines import BaselineResult


def summarize_baseline_results(results: list[BaselineResult], labels, thresholds: dict[str, float] | None = None) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    thresholds = thresholds or {}
    for result in results:
        threshold = thresholds.get(result.name, 0.5)
        metrics = compute_metrics_from_scores(labels, result.scores, threshold, prefix=result.name)
        rows.append({"model": result.name, **metrics})
    return pd.DataFrame(rows)

