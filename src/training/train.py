from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.blockchain.integrity_logger import BlockchainAnomalyLogger
from src.data.dataset_loaders import load_dataset
from src.data.feature_engineering import derive_cyber_features
from src.data.preprocessing import (
    clean_frame,
    fit_preprocessor,
    infer_feature_columns,
    transform_frame,
)
from src.data.splits import split_normal_then_test, temporal_train_val_test_split
from src.data.windowing import WindowedData, make_windows
from src.evaluation.metrics import compute_metrics_from_scores
from src.models.cyber_branch import CyberInconsistencyScorer
from src.models.fusion import HybridAnomalyModel
from src.models.lstm_autoencoder import LSTMAutoencoder
from src.training.calibration import calibrate_threshold
from src.training.early_stopping import EarlyStopping
from src.training.losses import reconstruction_mse
from src.training.optimizer_setup import create_optimizer
from src.utils.config_utils import dump_yaml
from src.utils.io_utils import append_row_csv, ensure_dir, write_csv, write_json
from src.utils.logging_utils import create_run_directory, setup_logger


class PhysicalWindowDataset(Dataset):
    def __init__(self, windows: np.ndarray) -> None:
        self.windows = windows.astype(np.float32)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> torch.Tensor:
        return torch.from_numpy(self.windows[index])


@dataclass
class PreparedData:
    train: WindowedData
    val: WindowedData
    test: WindowedData
    feature_columns: list[str]
    cyber_columns: list[str]
    label_column: str
    timestamp_column: str | None
    preprocessing_summary: dict[str, Any]


def prepare_data(config: dict[str, Any]) -> PreparedData:
    dataset_cfg = config["dataset"]
    preprocessing_cfg = config["preprocessing"]
    loaded = load_dataset(config)

    if loaded.test_frame is None:
        splits = temporal_train_val_test_split(
            loaded.train_frame,
            validation_fraction=dataset_cfg["validation_fraction"],
            test_fraction=dataset_cfg["test_fraction"],
        )
    else:
        splits = split_normal_then_test(
            train_frame=loaded.train_frame,
            test_frame=loaded.test_frame,
            validation_fraction=dataset_cfg["validation_fraction"],
        )

    clean_train, dropped_train = clean_frame(
        splits.train,
        label_column=loaded.label_column,
        timestamp_column=loaded.timestamp_column,
        max_missing_fraction=dataset_cfg["max_missing_fraction"],
    )
    feature_columns = infer_feature_columns(clean_train, loaded.label_column, loaded.timestamp_column)
    preprocessor = fit_preprocessor(clean_train, feature_columns, tuple(config["preprocessing"]["clip_quantiles"]))

    def _transform_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        cleaned, _ = clean_frame(
            frame,
            label_column=loaded.label_column,
            timestamp_column=loaded.timestamp_column,
            max_missing_fraction=dataset_cfg["max_missing_fraction"],
        )
        transformed = transform_frame(cleaned, preprocessor, loaded.label_column, loaded.timestamp_column)
        features = transformed[preprocessor.feature_columns]
        cyber = derive_cyber_features(
            transformed,
            preprocessor.feature_columns,
            actuator_prefixes=dataset_cfg["actuator_prefixes"],
            window=dataset_cfg["cyber_feature_window"],
        ).frame
        labels = transformed[loaded.label_column] if loaded.label_column in transformed.columns else pd.Series(0, index=transformed.index)
        timestamps = transformed[loaded.timestamp_column] if loaded.timestamp_column and loaded.timestamp_column in transformed.columns else None
        windowed = make_windows(
            physical_frame=features,
            cyber_frame=cyber,
            labels=labels,
            timestamps=timestamps,
            window_size=preprocessing_cfg["window_size"],
            stride=preprocessing_cfg["stride"],
            label_strategy=preprocessing_cfg["window_label_strategy"],
        )
        return transformed, windowed

    transformed_train, train_windows = _transform_split(splits.train)
    transformed_val, val_windows = _transform_split(splits.val)
    transformed_test, test_windows = _transform_split(splits.test)
    cyber_columns = derive_cyber_features(
        transformed_train,
        preprocessor.feature_columns,
        actuator_prefixes=dataset_cfg["actuator_prefixes"],
        window=dataset_cfg["cyber_feature_window"],
    ).feature_columns

    return PreparedData(
        train=train_windows,
        val=val_windows,
        test=test_windows,
        feature_columns=preprocessor.feature_columns,
        cyber_columns=cyber_columns,
        label_column=loaded.label_column,
        timestamp_column=loaded.timestamp_column,
        preprocessing_summary={
            "dropped_missing_columns": dropped_train,
            "dropped_constant_columns": preprocessor.dropped_columns,
            "feature_count": len(preprocessor.feature_columns),
            "cyber_feature_count": len(cyber_columns),
        },
    )


def train_model(config: dict[str, Any], prepared: PreparedData, run_dir: Path | None = None) -> dict[str, Any]:
    logger = setup_logger()
    experiment_name = config["experiment"]["name"]
    if run_dir is None:
        run_dir = create_run_directory(config["experiment"]["output_root"], experiment_name)
    dump_yaml(run_dir / "config_snapshot.yaml", config)

    device = torch.device(config["training"]["device"])
    model = LSTMAutoencoder(
        input_size=prepared.train.physical.shape[-1],
        hidden_size=config["model"]["hidden_size"],
        latent_size=config["model"]["latent_size"],
        num_layers=config["model"]["num_layers"],
        dropout=config["model"]["dropout"],
    ).to(device)
    optimizer = create_optimizer(model, config["training"]["learning_rate"], config["training"]["weight_decay"])
    early_stopping = EarlyStopping(
        patience=config["training"]["early_stopping_patience"],
        min_delta=config["training"]["min_delta"],
    )

    train_loader = DataLoader(
        PhysicalWindowDataset(prepared.train.physical[prepared.train.labels == 0]),
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        num_workers=config["training"]["num_workers"],
    )
    val_loader = DataLoader(
        PhysicalWindowDataset(prepared.val.physical[prepared.val.labels == 0]),
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=config["training"]["num_workers"],
    )

    history: list[dict[str, float]] = []
    best_checkpoint = run_dir / "checkpoints" / "best_model.pt"

    for epoch in range(config["training"]["epochs"]):
        model.train()
        epoch_losses = []
        for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}", leave=False):
            batch = batch.to(device)
            optimizer.zero_grad()
            output = model(batch)
            loss = reconstruction_mse(batch, output.reconstruction)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["training"]["grad_clip_norm"])
            optimizer.step()
            epoch_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                output = model(batch)
                val_losses.append(reconstruction_mse(batch, output.reconstruction).item())
        train_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
        val_loss = float(np.mean(val_losses)) if val_losses else train_loss
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss})
        logger.info("epoch=%s train_loss=%.6f val_loss=%.6f", epoch + 1, train_loss, val_loss)
        improved = early_stopping.update(val_loss)
        if improved:
            torch.save(model.state_dict(), best_checkpoint)
        if early_stopping.should_stop:
            logger.info("Early stopping triggered at epoch %s", epoch + 1)
            break

    if best_checkpoint.exists():
        model.load_state_dict(torch.load(best_checkpoint, map_location=device))

    cyber_scorer = CyberInconsistencyScorer()
    cyber_scorer.fit(prepared.val.cyber[prepared.val.labels == 0] if np.any(prepared.val.labels == 0) else prepared.val.cyber)
    hybrid = HybridAnomalyModel(model, cyber_scorer, config["model"]["fusion_weight"])

    val_scores = hybrid.score(prepared.val.physical, prepared.val.cyber, device)
    threshold = calibrate_threshold(
        scores=val_scores.fused_score,
        labels=prepared.val.labels,
        quantile=config["evaluation"]["threshold_quantile"],
    )
    test_scores = hybrid.score(prepared.test.physical, prepared.test.cyber, device)

    blockchain_logger = None
    blockchain_summary = {}
    if config["blockchain"]["enabled"]:
        blockchain_logger = BlockchainAnomalyLogger.from_config(config["blockchain"], run_dir / "blockchain")
        blockchain_summary = blockchain_logger.log_windows(
            timestamps=prepared.test.timestamps,
            cyber_scores=test_scores.cyber_score,
            fused_scores=test_scores.fused_score,
            physical_windows=prepared.test.physical,
            threshold=threshold,
        )

    metrics = compute_metrics_from_scores(
        labels=prepared.test.labels,
        scores=test_scores.fused_score,
        threshold=threshold,
        prefix="hybrid",
    )
    metrics.update(
        {
            "threshold": threshold,
            "run_dir": str(run_dir),
            "feature_count": len(prepared.feature_columns),
            "cyber_feature_count": len(prepared.cyber_columns),
        }
    )
    metrics.update(blockchain_summary)

    predictions = pd.DataFrame(
        {
            "timestamp": prepared.test.timestamps,
            "label": prepared.test.labels,
            "physical_score": test_scores.physical_score,
            "cyber_score": test_scores.cyber_score,
            "fused_score": test_scores.fused_score,
            "prediction": (test_scores.fused_score >= threshold).astype(int),
        }
    )

    write_csv(run_dir / "training_history.csv", pd.DataFrame(history))
    write_csv(run_dir / "predictions.csv", predictions)
    write_json(run_dir / "metrics.json", metrics)
    append_row_csv(run_dir / "metrics.csv", metrics)
    write_json(run_dir / "preprocessing_summary.json", prepared.preprocessing_summary)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "threshold": threshold,
            "feature_columns": prepared.feature_columns,
            "cyber_columns": prepared.cyber_columns,
            "cyber_mean": cyber_scorer.stats.mean if cyber_scorer.stats else None,
            "cyber_std": cyber_scorer.stats.std if cyber_scorer.stats else None,
        },
        run_dir / "checkpoints" / "final_model.pt",
    )
    return {
        "run_dir": str(run_dir),
        "metrics": metrics,
        "predictions": predictions,
        "history": history,
    }

