from __future__ import annotations

import torch

from src.models.lstm_autoencoder import LSTMAutoencoder


def test_lstm_autoencoder_forward() -> None:
    model = LSTMAutoencoder(input_size=5, hidden_size=8, latent_size=4, num_layers=2, dropout=0.1)
    inputs = torch.randn(3, 10, 5)
    output = model(inputs)
    assert output.reconstruction.shape == inputs.shape
    assert output.latent.shape == (3, 4)

