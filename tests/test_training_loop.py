from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pandas as pd

from src.training.train import prepare_data, train_model


def test_training_loop_runs(tmp_path: Path, monkeypatch) -> None:
    frame = pd.DataFrame(
        {
            "label": [0] * 80 + [1] * 20,
            "DATETIME": list(range(100)),
            "S1": [i * 0.1 for i in range(100)],
            "P1": [i % 2 for i in range(100)],
        }
    )
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"
    frame.iloc[:80].assign(label=0).to_csv(train_path, index=False)
    frame.iloc[80:].to_csv(test_path, index=False)

    config = {
        "experiment": {"name": "unit_test", "output_root": str(tmp_path), "seed": 1},
        "dataset": {
            "name": "batadal",
            "train_path": str(train_path),
            "test_path": str(test_path),
            "validation_fraction": 0.2,
            "test_fraction": 0.0,
            "max_missing_fraction": 0.5,
            "actuator_prefixes": ["P"],
            "cyber_feature_window": 4,
        },
        "preprocessing": {"clip_quantiles": [0.01, 0.99], "window_size": 4, "stride": 1, "window_label_strategy": "any_anomaly"},
        "model": {"hidden_size": 8, "latent_size": 4, "num_layers": 1, "dropout": 0.0, "fusion_weight": 0.7},
        "training": {
            "device": "cpu",
            "epochs": 2,
            "batch_size": 8,
            "learning_rate": 0.001,
            "weight_decay": 0.0,
            "grad_clip_norm": 1.0,
            "num_workers": 0,
            "early_stopping_patience": 2,
            "min_delta": 0.0,
        },
        "evaluation": {"threshold_quantile": 0.95},
        "blockchain": {
            "enabled": False,
            "block_size": 4,
            "validator_counts": [4],
            "smart_contract": {"max_value_zscore": 8.0},
        },
    }
    prepared = prepare_data(config)
    result = train_model(config, prepared)
    assert "metrics" in result
    assert Path(result["run_dir"]).exists()

