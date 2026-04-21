from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class AutoencoderOutput:
    reconstruction: torch.Tensor
    latent: torch.Tensor


class LSTMAutoencoder(nn.Module):
    """Stacked LSTM autoencoder for physical-process temporal modeling."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        latent_size: int,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.latent_size = latent_size
        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.to_latent = nn.Sequential(nn.Linear(hidden_size, latent_size), nn.Tanh())
        self.decoder_input = nn.Sequential(nn.Linear(latent_size, hidden_size), nn.Tanh())
        self.decoder = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.output_layer = nn.Linear(hidden_size, input_size)

    def forward(self, inputs: torch.Tensor) -> AutoencoderOutput:
        encoded, (hidden, _) = self.encoder(inputs)
        latent = self.to_latent(hidden[-1])
        repeated = self.decoder_input(latent).unsqueeze(1).repeat(1, inputs.size(1), 1)
        decoded, _ = self.decoder(repeated)
        reconstruction = self.output_layer(decoded)
        return AutoencoderOutput(reconstruction=reconstruction, latent=latent)

