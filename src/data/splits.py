from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class SplitFrames:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def temporal_train_val_test_split(
    frame: pd.DataFrame,
    validation_fraction: float,
    test_fraction: float,
) -> SplitFrames:
    n_rows = len(frame)
    test_start = int(n_rows * (1.0 - test_fraction))
    val_start = int(test_start * (1.0 - validation_fraction))
    train = frame.iloc[:val_start].reset_index(drop=True)
    val = frame.iloc[val_start:test_start].reset_index(drop=True)
    test = frame.iloc[test_start:].reset_index(drop=True)
    return SplitFrames(train=train, val=val, test=test)


def split_normal_then_test(
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    validation_fraction: float,
) -> SplitFrames:
    val_start = int(len(train_frame) * (1.0 - validation_fraction))
    train = train_frame.iloc[:val_start].reset_index(drop=True)
    val = train_frame.iloc[val_start:].reset_index(drop=True)
    return SplitFrames(train=train, val=val, test=test_frame.reset_index(drop=True))

