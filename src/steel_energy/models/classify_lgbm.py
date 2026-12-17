"""Ladder stage 2 for Task B: LightGBM over the same feature matrix.

`class_weight="balanced"` for the same reason as stage 1: the deviating days
this milestone is graded on are dominated by one class, and an unweighted
model scores the baseline's macro-F1 by ignoring the other two.

`day_of_week` and `tariff_period` are declared categorical rather than left as
integers or strings, so the trees split on set membership instead of on an
ordering that does not exist.
"""

from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

DEFAULT_CLASSIFY_PARAMS: dict[str, Any] = {
    "objective": "multiclass",
    "num_class": 3,
    "n_estimators": 400,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 20,
    "class_weight": "balanced",
    "verbose": -1,
}

CATEGORICAL_FEATURES = ("day_of_week", "tariff_period")


def _as_model_frame(X: pd.DataFrame) -> pd.DataFrame:
    """Cast the categorical columns, leaving everything else untouched."""
    frame = X.copy()
    for column in CATEGORICAL_FEATURES:
        if column in frame.columns:
            frame[column] = frame[column].astype("category")
    return frame


class LgbmClassifier:
    """LightGBM multiclass over the Task B feature matrix."""

    def __init__(self, *, params: dict[str, Any] | None = None, seed: int = 42) -> None:
        merged = {**DEFAULT_CLASSIFY_PARAMS, **(params or {})}
        merged.pop("random_state", None)
        self.model = LGBMClassifier(**merged, random_state=seed)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        present = [c for c in CATEGORICAL_FEATURES if c in X.columns]
        self.model.fit(_as_model_frame(X), y, categorical_feature=present)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model.predict(_as_model_frame(X)))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model.predict_proba(_as_model_frame(X)), dtype=float)

    @property
    def classes_(self) -> np.ndarray:
        return np.asarray(self.model.classes_)


def fit_lgbm_classifier(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    params: dict[str, Any] | None = None,
    seed: int = 42,
    schedule_prediction: Any = None,
) -> LgbmClassifier:
    """Fit stage 2. ``schedule_prediction`` is accepted and ignored so every
    ladder stage shares one call signature."""
    model = LgbmClassifier(params=params, seed=seed)
    model.fit(X, y)
    return model
