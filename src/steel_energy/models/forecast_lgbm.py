"""Ladder stage 2: LightGBM with L1 loss.

L1 rather than L2 because the metric is MAE and the target is sharply
bimodal: squared loss would drag idle-day predictions upward to hedge against
the production days it also has to fit.

No imputer. A missing lag is information here -- "this slot had no D-14
observation" usually means the day sits in the first fortnight of training --
and LightGBM learns a split direction for missing values natively. That is
also why the feature builder leaves NaN alone and stage 1 keeps its imputer
inside its own pipeline.
"""

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "objective": "regression_l1",
    "n_estimators": 400,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 20,
    "verbose": -1,
}

#: Declared to LightGBM as categorical rather than ordinal.
CATEGORICAL_FEATURES = ("day_of_week", "tariff_period")


def _as_model_frame(X: pd.DataFrame) -> pd.DataFrame:
    """Cast the categorical columns so LightGBM treats them as categories."""
    frame = X.copy()
    for column in CATEGORICAL_FEATURES:
        frame[column] = frame[column].astype("category")
    return frame


class LgbmForecaster:
    """LightGBM regressor over the shared feature frame."""

    def __init__(self, *, params: dict[str, Any] | None = None, seed: int = 42) -> None:
        self.params = {**DEFAULT_LGBM_PARAMS, **(params or {}), "random_state": seed}
        self.model = lgb.LGBMRegressor(**self.params)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        self.model.fit(_as_model_frame(X), y, categorical_feature=list(CATEGORICAL_FEATURES))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model.predict(_as_model_frame(X)), dtype=float)


def fit_lgbm(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    params: dict[str, Any] | None = None,
    seed: int = 42,
) -> LgbmForecaster:
    """Fit stage 2."""
    model = LgbmForecaster(params=params, seed=seed)
    model.fit(X, y)
    return model
