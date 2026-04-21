from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class WindowedData:
    physical: np.ndarray
    cyber: np.ndarray
    labels: np.ndarray
    timestamps: np.ndarray


def aggregate_window_labels(labels: np.ndarray, strategy: str) -> int:
    if strategy == "all_anomaly":
        return int(np.all(labels > 0))
    return int(np.any(labels > 0))


def make_windows(
    physical_frame: pd.DataFrame,
    cyber_frame: pd.DataFrame,
    labels: pd.Series,
    timestamps: pd.Series | None,
    window_size: int,
    stride: int,
    label_strategy: str,
) -> WindowedData:
    physical = physical_frame.to_numpy(dtype=np.float32)
    cyber = cyber_frame.to_numpy(dtype=np.float32)
    label_values = labels.to_numpy(dtype=np.int64)
    if timestamps is None:
        timestamp_values = np.arange(len(physical))
    else:
        timestamp_values = timestamps.to_numpy()

    physical_windows: list[np.ndarray] = []
    cyber_windows: list[np.ndarray] = []
    window_labels: list[int] = []
    window_timestamps: list[object] = []

    for start in range(0, len(physical) - window_size + 1, stride):
        end = start + window_size
        physical_windows.append(physical[start:end])
        cyber_windows.append(cyber[start:end].mean(axis=0))
        window_labels.append(aggregate_window_labels(label_values[start:end], label_strategy))
        window_timestamps.append(timestamp_values[end - 1])

    if not physical_windows:
        raise ValueError("Windowing produced zero samples. Reduce the window size or provide more data.")
    return WindowedData(
        physical=np.stack(physical_windows),
        cyber=np.stack(cyber_windows),
        labels=np.asarray(window_labels),
        timestamps=np.asarray(window_timestamps),
    )
