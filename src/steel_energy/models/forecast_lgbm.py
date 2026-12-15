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


# --- Ladder stage 3: quantile intervals --------------------------------------

QUANTILES = (0.1, 0.5, 0.9)
QUANTILE_NAMES = ("p10", "p50", "p90")


class QuantileForecaster:
    """Three LightGBM quantile models, returned as a non-crossing band.

    Fitted independently, the three can disagree: a p10 model can predict
    above the p90 model on some rows, which would make the interval inverted
    and its coverage meaningless. Sorting each row restores the ordering the
    quantiles are supposed to have, which is the standard remedy and is
    cheaper and more stable than a joint monotone fit.
    """

    def __init__(self, *, params: dict[str, Any] | None = None, seed: int = 42) -> None:
        base = {**DEFAULT_LGBM_PARAMS, **(params or {})}
        base.pop("objective", None)
        self.models = {
            name: lgb.LGBMRegressor(objective="quantile", alpha=quantile, random_state=seed, **base)
            for name, quantile in zip(QUANTILE_NAMES, QUANTILES, strict=True)
        }

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        frame = _as_model_frame(X)
        for model in self.models.values():
            model.fit(frame, y, categorical_feature=list(CATEGORICAL_FEATURES))

    def predict_quantiles(self, X: pd.DataFrame) -> pd.DataFrame:
        """P10/P50/P90 per row, sorted so the three can never cross."""
        frame = _as_model_frame(X)
        raw = pd.DataFrame(
            {name: model.predict(frame) for name, model in self.models.items()},
            index=X.index,
        )
        ordered = np.sort(raw.to_numpy(), axis=1)
        return pd.DataFrame(ordered, columns=list(QUANTILE_NAMES), index=X.index)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.predict_quantiles(X)["p50"].to_numpy(), dtype=float)


def fit_quantile_lgbm(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    params: dict[str, Any] | None = None,
    seed: int = 42,
) -> QuantileForecaster:
    """Fit stage 3."""
    model = QuantileForecaster(params=params, seed=seed)
    model.fit(X, y)
    return model
