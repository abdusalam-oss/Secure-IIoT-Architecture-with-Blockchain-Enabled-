from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from src.data.preprocessing import min_max_scale
from src.models.cyber_branch import CyberInconsistencyScorer
from src.models.lstm_autoencoder import LSTMAutoencoder


@dataclass
class HybridScores:
    physical_score: np.ndarray
    cyber_score: np.ndarray
    fused_score: np.ndarray


class HybridAnomalyModel:
    """Wrapper around the physical autoencoder and cyber scoring branch."""

    def __init__(self, autoencoder: LSTMAutoencoder, cyber_scorer: CyberInconsistencyScorer, fusion_weight: float) -> None:
        self.autoencoder = autoencoder
        self.cyber_scorer = cyber_scorer
        self.fusion_weight = fusion_weight

    @staticmethod
    def reconstruction_error(inputs: torch.Tensor, reconstruction: torch.Tensor) -> torch.Tensor:
        return torch.mean(torch.square(inputs - reconstruction), dim=(1, 2))

    def score(self, physical_windows: np.ndarray, cyber_windows: np.ndarray, device: torch.device) -> HybridScores:
        self.autoencoder.eval()
        with torch.no_grad():
            batch = torch.as_tensor(physical_windows, dtype=torch.float32, device=device)
            output = self.autoencoder(batch)
            physical = self.reconstruction_error(batch, output.reconstruction).cpu().numpy()
        cyber = self.cyber_scorer.score(cyber_windows)
        fused = self.fusion_weight * min_max_scale(physical) + (1.0 - self.fusion_weight) * min_max_scale(cyber)
        return HybridScores(physical_score=physical, cyber_score=cyber, fused_score=fused)

