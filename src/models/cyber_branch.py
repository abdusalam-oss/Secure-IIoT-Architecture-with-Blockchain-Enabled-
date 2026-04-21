from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CyberStatistics:
    mean: np.ndarray
    std: np.ndarray


class CyberInconsistencyScorer:
    """Validation-statistics cyber branch described in the manuscript."""

    def __init__(self) -> None:
        self.stats: CyberStatistics | None = None

    def fit(self, cyber_features: np.ndarray) -> None:
        mean = cyber_features.mean(axis=0)
        std = cyber_features.std(axis=0)
        std[std == 0.0] = 1.0
        self.stats = CyberStatistics(mean=mean, std=std)

    def score(self, cyber_features: np.ndarray) -> np.ndarray:
        if self.stats is None:
            raise RuntimeError("CyberInconsistencyScorer must be fitted before scoring.")
        z = (cyber_features - self.stats.mean) / self.stats.std
        return np.sqrt(np.mean(np.square(z), axis=1))

