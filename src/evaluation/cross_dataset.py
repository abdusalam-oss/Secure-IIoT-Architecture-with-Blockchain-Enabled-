from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.preprocessing import min_max_scale
from src.evaluation.metrics import compute_metrics_from_scores
from src.models.cyber_branch import CyberInconsistencyScorer
from src.models.lstm_autoencoder import LSTMAutoencoder
from src.training.calibration import calibrate_threshold
from src.training.early_stopping import EarlyStopping
from src.training.losses import reconstruction_mse
from src.training.optimizer_setup import create_optimizer
from src.training.train import prepare_data
from src.utils.config_utils import dump_yaml
from src.utils.io_utils import write_csv
from src.utils.logging_utils import create_run_directory


class _WindowDataset(Dataset):
    def __init__(self, array: np.ndarray) -> None:
        self.array = array.astype(np.float32)

    def __len__(self) -> int:
        return len(self.array)

    def __getitem__(self, index: int) -> torch.Tensor:
        return torch.from_numpy(self.array[index])


def _shared_transfer_representation(physical_windows: np.ndarray) -> np.ndarray:
    """Create a fixed-size temporal representation shared across heterogeneous datasets."""
    mean = np.mean(physical_windows, axis=2)
    std = np.std(physical_windows, axis=2)
    min_ = np.min(physical_windows, axis=2)
    max_ = np.max(physical_windows, axis=2)
    return np.stack([mean, std, min_, max_], axis=2).astype(np.float32)


def _score_model(model: LSTMAutoencoder, windows: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        batch = torch.as_tensor(windows, dtype=torch.float32, device=device)
        output = model(batch)
        errors = torch.mean(torch.square(batch - output.reconstruction), dim=(1, 2))
        return errors.cpu().numpy()


def _train_source_model(source_config: dict, source_prepared, device: torch.device) -> tuple[LSTMAutoencoder, CyberInconsistencyScorer, float]:
    source_train = _shared_transfer_representation(source_prepared.train.physical[source_prepared.train.labels == 0])
    source_val = _shared_transfer_representation(source_prepared.val.physical)
    model = LSTMAutoencoder(
        input_size=source_train.shape[-1],
        hidden_size=source_config["model"]["hidden_size"],
        latent_size=source_config["model"]["latent_size"],
        num_layers=source_config["model"]["num_layers"],
        dropout=source_config["model"]["dropout"],
    ).to(device)
    optimizer = create_optimizer(model, source_config["training"]["learning_rate"], source_config["training"]["weight_decay"])
    early_stopping = EarlyStopping(
        patience=source_config["training"]["early_stopping_patience"],
        min_delta=source_config["training"]["min_delta"],
    )
    train_loader = DataLoader(_WindowDataset(source_train), batch_size=source_config["training"]["batch_size"], shuffle=True)
    val_loader = DataLoader(_WindowDataset(source_val[source_prepared.val.labels == 0]), batch_size=source_config["training"]["batch_size"], shuffle=False)
    best_state = None

    for _ in range(source_config["training"]["epochs"]):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            output = model(batch)
            loss = reconstruction_mse(batch, output.reconstruction)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), source_config["training"]["grad_clip_norm"])
            optimizer.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                output = model(batch)
                val_losses.append(reconstruction_mse(batch, output.reconstruction).item())
        mean_val = float(np.mean(val_losses)) if val_losses else 0.0
        if early_stopping.update(mean_val):
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if early_stopping.should_stop:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    cyber_scorer = CyberInconsistencyScorer()
    cyber_scorer.fit(source_prepared.val.cyber[source_prepared.val.labels == 0] if np.any(source_prepared.val.labels == 0) else source_prepared.val.cyber)
    val_physical = _score_model(model, source_val, device)
    val_cyber = cyber_scorer.score(source_prepared.val.cyber)
    fused_val = source_config["model"]["fusion_weight"] * min_max_scale(val_physical) + (1.0 - source_config["model"]["fusion_weight"]) * min_max_scale(val_cyber)
    threshold = calibrate_threshold(fused_val, source_prepared.val.labels, source_config["evaluation"]["threshold_quantile"])
    return model, cyber_scorer, threshold


def run_cross_dataset(config: dict) -> Path:
    root_run = create_run_directory(config["experiment"]["output_root"], config["experiment"]["name"])
    device = torch.device(config["training"]["device"])
    rows: list[dict] = []

    for train_dataset in config["cross_dataset"]["train_datasets"]:
        source_config = deepcopy(config)
        source_config["dataset"]["name"] = train_dataset
        source_prepared = prepare_data(source_config)
        model, cyber_scorer, threshold = _train_source_model(source_config, source_prepared, device)

        for test_dataset in config["cross_dataset"]["test_datasets"]:
            target_config = deepcopy(config)
            target_config["dataset"]["name"] = test_dataset
            target_prepared = prepare_data(target_config)
            target_physical_repr = _shared_transfer_representation(target_prepared.test.physical)
            physical_scores = _score_model(model, target_physical_repr, device)
            cyber_scores = cyber_scorer.score(target_prepared.test.cyber)
            fused = source_config["model"]["fusion_weight"] * min_max_scale(physical_scores) + (1.0 - source_config["model"]["fusion_weight"]) * min_max_scale(cyber_scores)
            metrics = compute_metrics_from_scores(target_prepared.test.labels, fused, threshold, prefix="")
            rows.append(
                {
                    "train_dataset": train_dataset,
                    "test_dataset": test_dataset,
                    "threshold": threshold,
                    **metrics,
                }
            )

    summary = pd.DataFrame(rows)
    write_csv(root_run / "cross_dataset_summary.csv", summary)
    dump_yaml(root_run / "config_snapshot.yaml", config)
    return root_run
