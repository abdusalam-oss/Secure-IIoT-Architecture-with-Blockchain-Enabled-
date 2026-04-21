from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.feature_engineering import derive_cyber_features
from src.data.preprocessing import fit_preprocessor, infer_feature_columns, transform_frame
from src.data.windowing import make_windows


def test_data_pipeline_window_shapes() -> None:
    frame = pd.DataFrame(
        {
            "label": [0] * 40,
            "A": np.linspace(0, 1, 40),
            "PUMP_1": [0, 1] * 20,
            "B": np.linspace(1, 2, 40),
        }
    )
    feature_columns = infer_feature_columns(frame, "label", None)
    artifacts = fit_preprocessor(frame, feature_columns, (0.01, 0.99))
    transformed = transform_frame(frame, artifacts, "label", None)
    cyber = derive_cyber_features(transformed, artifacts.feature_columns, ["PUMP"], 5).frame
    windowed = make_windows(
        physical_frame=transformed[artifacts.feature_columns],
        cyber_frame=cyber,
        labels=transformed["label"],
        timestamps=None,
        window_size=8,
        stride=2,
        label_strategy="any_anomaly",
    )
    assert windowed.physical.shape[1] == 8
    assert windowed.cyber.shape[0] == windowed.physical.shape[0]

