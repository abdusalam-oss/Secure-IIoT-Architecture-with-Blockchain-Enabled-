from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class CyberFeatureSet:
    frame: pd.DataFrame
    feature_columns: list[str]


def identify_actuator_columns(columns: list[str], prefixes: list[str]) -> list[str]:
    actuator_columns: list[str] = []
    for column in columns:
        upper = column.upper()
        if any(prefix.upper() in upper for prefix in prefixes):
            actuator_columns.append(column)
    return actuator_columns


def derive_cyber_features(
    frame: pd.DataFrame,
    feature_columns: list[str],
    actuator_prefixes: list[str],
    window: int,
) -> CyberFeatureSet:
    """Derive cyber-surrogate features from process and control metadata.

    The manuscript references communication and control metadata that are not
    consistently present in public historian tables. This implementation derives
    compatible surrogate indicators from control-state changes, event density,
    timing irregularity, and command consistency within the available signals.
    """

    numeric = frame[feature_columns].copy()
    actuator_columns = identify_actuator_columns(feature_columns, actuator_prefixes)
    sensor_columns = [col for col in feature_columns if col not in actuator_columns]

    cyber = pd.DataFrame(index=frame.index)
    if sensor_columns:
        deltas = numeric[sensor_columns].diff().abs().fillna(0.0)
        cyber["sensor_delta_mean"] = deltas.mean(axis=1)
        cyber["sensor_delta_std"] = deltas.std(axis=1).fillna(0.0)
        rolling = numeric[sensor_columns].rolling(window=window, min_periods=1)
        cyber["sensor_window_var"] = rolling.var().mean(axis=1).fillna(0.0)
        cyber["sensor_event_density"] = (deltas > 1e-6).mean(axis=1)
    else:
        cyber["sensor_delta_mean"] = 0.0
        cyber["sensor_delta_std"] = 0.0
        cyber["sensor_window_var"] = 0.0
        cyber["sensor_event_density"] = 0.0

    if actuator_columns:
        act = numeric[actuator_columns].fillna(method="ffill").fillna(0.0)
        transitions = act.diff().abs().fillna(0.0)
        cyber["actuator_transition_count"] = (transitions > 0).sum(axis=1)
        cyber["actuator_transition_rate"] = transitions.mean(axis=1)
        cyber["actuator_unique_state_ratio"] = act.rolling(window=window, min_periods=1).apply(
            lambda arr: len(np.unique(arr)) / max(len(arr), 1), raw=True
        ).mean(axis=1)
        command_counts = (act.diff().abs() > 0).rolling(window=window, min_periods=1).sum()
        cyber["command_frequency"] = command_counts.mean(axis=1)
    else:
        cyber["actuator_transition_count"] = 0.0
        cyber["actuator_transition_rate"] = 0.0
        cyber["actuator_unique_state_ratio"] = 0.0
        cyber["command_frequency"] = 0.0

    cyber["global_zscore_energy"] = (numeric.abs().mean(axis=1)).astype(float)
    cyber["cross_channel_inconsistency"] = numeric.diff().abs().mean(axis=1).fillna(0.0)
    cyber = cyber.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return CyberFeatureSet(frame=cyber, feature_columns=cyber.columns.tolist())

