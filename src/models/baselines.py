from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.svm import OneClassSVM


@dataclass
class BaselineResult:
    name: str
    scores: np.ndarray
    predictions: np.ndarray


def flatten_physical_windows(physical_windows: np.ndarray) -> np.ndarray:
    return physical_windows.reshape(physical_windows.shape[0], -1)


def combine_features(physical_windows: np.ndarray, cyber_windows: np.ndarray) -> np.ndarray:
    return np.concatenate([flatten_physical_windows(physical_windows), cyber_windows], axis=1)


class BaselineSuite:
    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.ocsvm = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05)
        self.iforest = IsolationForest(n_estimators=200, contamination=0.05, random_state=seed)
        self.random_forest = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced_subsample",
        )

    def fit_unsupervised(self, train_features: np.ndarray) -> None:
        self.ocsvm.fit(train_features)
        self.iforest.fit(train_features)

    def fit_supervised(self, train_features: np.ndarray, train_labels: np.ndarray) -> None:
        self.random_forest.fit(train_features, train_labels)

    def score_ocsvm(self, test_features: np.ndarray) -> BaselineResult:
        raw = -self.ocsvm.decision_function(test_features)
        preds = (self.ocsvm.predict(test_features) == -1).astype(int)
        return BaselineResult("one_class_svm", raw, preds)

    def score_iforest(self, test_features: np.ndarray) -> BaselineResult:
        raw = -self.iforest.decision_function(test_features)
        preds = (self.iforest.predict(test_features) == -1).astype(int)
        return BaselineResult("isolation_forest", raw, preds)

    def score_random_forest(self, test_features: np.ndarray) -> BaselineResult:
        proba = self.random_forest.predict_proba(test_features)[:, 1]
        preds = (proba >= 0.5).astype(int)
        return BaselineResult("random_forest", proba, preds)
