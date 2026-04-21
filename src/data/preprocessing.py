from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class PreprocessingArtifacts:
    feature_columns: list[str]
    means: pd.Series
    stds: pd.Series
    medians: pd.Series
    clip_lower: pd.Series
    clip_upper: pd.Series
    dropped_columns: list[str]


def _safe_numeric_frame(frame: pd.DataFrame) -> pd.DataFrame:
    converted = frame.copy()
    for column in converted.columns:
        converted[column] = pd.to_numeric(converted[column], errors="coerce")
    return converted


def clean_frame(
    frame: pd.DataFrame,
    label_column: str | None,
    timestamp_column: str | None,
    max_missing_fraction: float = 0.2,
) -> tuple[pd.DataFrame, list[str]]:
    preserved = [column for column in [label_column, timestamp_column] if column and column in frame.columns]
    features = frame.drop(columns=preserved, errors="ignore")
    features = _safe_numeric_frame(features)
    missing_fraction = features.isna().mean()
    dropped_columns = missing_fraction[missing_fraction > max_missing_fraction].index.tolist()
    features = features.drop(columns=dropped_columns, errors="ignore")
    result = pd.concat([frame[preserved], features], axis=1)
    return result, dropped_columns


def fit_preprocessor(train_df: pd.DataFrame, feature_columns: list[str], clip_quantiles: tuple[float, float]) -> PreprocessingArtifacts:
    features = train_df[feature_columns]
    means = features.mean(axis=0)
    stds = features.std(axis=0).replace(0, 1.0).fillna(1.0)
    medians = features.median(axis=0)
    clip_lower = features.quantile(clip_quantiles[0], axis=0)
    clip_upper = features.quantile(clip_quantiles[1], axis=0)
    dropped_constant = [col for col in feature_columns if features[col].nunique(dropna=False) <= 1]
    return PreprocessingArtifacts(
        feature_columns=[col for col in feature_columns if col not in dropped_constant],
        means=means,
        stds=stds,
        medians=medians,
        clip_lower=clip_lower,
        clip_upper=clip_upper,
        dropped_columns=dropped_constant,
    )


def transform_frame(
    frame: pd.DataFrame,
    artifacts: PreprocessingArtifacts,
    label_column: str | None,
    timestamp_column: str | None,
) -> pd.DataFrame:
    metadata = frame[[c for c in [timestamp_column, label_column] if c and c in frame.columns]].copy()
    features = frame[artifacts.feature_columns].copy()
    features = features.fillna(artifacts.medians)
    features = features.clip(lower=artifacts.clip_lower[artifacts.feature_columns], upper=artifacts.clip_upper[artifacts.feature_columns], axis=1)
    features = (features - artifacts.means[artifacts.feature_columns]) / artifacts.stds[artifacts.feature_columns]
    return pd.concat([metadata, features], axis=1)


def infer_feature_columns(frame: pd.DataFrame, label_column: str | None, timestamp_column: str | None) -> list[str]:
    excluded = {col for col in [label_column, timestamp_column] if col}
    return [column for column in frame.columns if column not in excluded]


def binary_labels(series: pd.Series) -> pd.Series:
    lowered = series.astype(str).str.strip().str.lower()
    return lowered.map(
        {
            "normal": 0,
            "attack": 1,
            "1": 0,
            "-1": 1,
            "0": 0,
            "true": 1,
            "false": 0,
        }
    ).fillna(pd.to_numeric(series, errors="coerce")).fillna(0).astype(int).clip(0, 1)


def min_max_scale(values: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    v_min = np.min(values)
    v_max = np.max(values)
    return (values - v_min) / max(v_max - v_min, eps)

