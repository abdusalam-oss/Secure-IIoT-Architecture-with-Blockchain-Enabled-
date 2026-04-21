from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .preprocessing import binary_labels


@dataclass
class LoadedDataset:
    train_frame: pd.DataFrame
    test_frame: pd.DataFrame | None
    label_column: str
    timestamp_column: str | None
    metadata: dict[str, Any]


def _read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {path}. Download it from the official source or update the config path."
        )
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin1")


def _detect_label_column(frame: pd.DataFrame) -> str:
    candidates = [
        "ATT_FLAG",
        "label",
        "Label",
        "attack",
        "Attack",
        "Normal/Attack",
        "Attack LABLE (1:No Attack, -1:Attack)",
    ]
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
    raise ValueError(f"Could not detect a label column. Available columns: {list(frame.columns)[:20]}")


def _prepare_batadal(train_path: str | Path, test_path: str | Path | None) -> LoadedDataset:
    train = _read_table(train_path)
    test = _read_table(test_path) if test_path else None
    reference = test if test is not None else train
    label_column = "ATT_FLAG" if "ATT_FLAG" in reference.columns else _detect_label_column(reference)
    timestamp_column = "DATETIME" if "DATETIME" in train.columns else None
    if label_column not in train.columns:
        train[label_column] = 0
    train[label_column] = binary_labels(train[label_column])
    if test is not None:
        test[label_column] = binary_labels(test[label_column])
    return LoadedDataset(train_frame=train, test_frame=test, label_column=label_column, timestamp_column=timestamp_column, metadata={"dataset": "batadal"})


def _prepare_wadi(train_path: str | Path, test_path: str | Path | None) -> LoadedDataset:
    train = _read_table(train_path)
    test = _read_table(test_path) if test_path else None
    label_column = _detect_label_column(test if test is not None else train)
    timestamp_column = "Row" if "Row" in train.columns else None
    train[label_column] = 0
    if test is not None:
        test[label_column] = binary_labels(test[label_column])
    return LoadedDataset(train_frame=train, test_frame=test, label_column=label_column, timestamp_column=timestamp_column, metadata={"dataset": "wadi"})


def _prepare_swat(train_path: str | Path, test_path: str | Path | None) -> LoadedDataset:
    train = _read_table(train_path)
    test = _read_table(test_path) if test_path else None
    reference = test if test is not None else train
    label_column = "Normal/Attack" if "Normal/Attack" in reference.columns else _detect_label_column(reference)
    timestamp_column = "Timestamp" if "Timestamp" in train.columns else None
    if label_column not in train.columns:
        train[label_column] = "Normal"
    train[label_column] = binary_labels(train[label_column])
    if test is not None:
        test[label_column] = binary_labels(test[label_column])
    return LoadedDataset(train_frame=train, test_frame=test, label_column=label_column, timestamp_column=timestamp_column, metadata={"dataset": "swat"})


def resolve_default_paths(dataset_name: str, root_dir: str | Path) -> tuple[Path | None, Path | None]:
    root = Path(root_dir)
    if dataset_name == "batadal":
        return root / "batadal" / "BATADAL_dataset03.csv", root / "batadal" / "BATADAL_dataset04_manualflags.csv"
    if dataset_name == "wadi":
        return root / "wadi" / "WADI_14days_new.csv", root / "wadi" / "WADI_attackdataLABLE.csv"
    if dataset_name == "swat":
        return root / "swat" / "SWaT_Dataset_Normal_v1.csv", root / "swat" / "SWaT_Dataset_Attack_v0.csv"
    raise ValueError(f"Unknown dataset '{dataset_name}'.")


def load_dataset(config: dict[str, Any]) -> LoadedDataset:
    dataset_cfg = config["dataset"]
    name = dataset_cfg["name"].lower()
    train_path = dataset_cfg.get("train_path")
    test_path = dataset_cfg.get("test_path")
    if not train_path:
        train_path, test_path = resolve_default_paths(name, dataset_cfg.get("root_dir", "data/raw"))
    if name == "batadal":
        return _prepare_batadal(train_path, test_path)
    if name == "wadi":
        return _prepare_wadi(train_path, test_path)
    if name == "swat":
        return _prepare_swat(train_path, test_path)
    raise ValueError(f"Unknown dataset '{name}'.")
