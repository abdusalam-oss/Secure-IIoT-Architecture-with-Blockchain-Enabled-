from __future__ import annotations

import torch


def reconstruction_mse(inputs: torch.Tensor, reconstruction: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.square(inputs - reconstruction))

