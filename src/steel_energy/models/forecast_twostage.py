"""Ladder stage 4: P(the plant runs) x the load profile if it does.

A single regressor on this data has to serve two populations at once. Idle
days draw about 290 kWh and producing days several thousand, with almost
nothing in between, so one model hedges: it predicts something in the gap and
is badly wrong on every day. design.md names this as the prototype's largest
error source, with Sunday 11 Nov 2018 as the example.

Splitting it lets each part answer the question it can: a classifier decides
whether tomorrow is a production day from the calendar and recent history,
and a regressor fitted on production days only learns the shape of a working
day without idle days dragging it down. The product is the expected load,
which also degrades gracefully -- an uncertain day is scaled down rather than
being forced to one side.
"""

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from steel_energy.features.aggregates import PRODUCTION_DAY_KWH
from steel_energy.features.build import INDEX_NAMES
from steel_energy.models.forecast_lgbm import (
    CATEGORICAL_FEATURES,
    DEFAULT_LGBM_PARAMS,
    _as_model_frame,
)

DAY_LEVEL = INDEX_NAMES[0]

CLASSIFIER_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "verbose": -1,
}


def production_day_labels(y: pd.Series) -> pd.Series:
    """One label per row: did that row's own day exceed the production floor?

    The threshold is the same one the D-1/D-7 aggregate features use, so the
    classifier's target and its inputs agree on what "producing" means.
    """
    daily_total = y.groupby(level=DAY_LEVEL).transform("sum")
    return (daily_total > PRODUCTION_DAY_KWH).astype(int)


class TwoStageForecaster:
    """Expected load: P(production day) times the producing-day profile."""

    def __init__(self, *, params: dict[str, Any] | None = None, seed: int = 42) -> None:
        self.classifier = lgb.LGBMClassifier(**CLASSIFIER_PARAMS, random_state=seed)
        self.profile = lgb.LGBMRegressor(
            **{**DEFAULT_LGBM_PARAMS, **(params or {})}, random_state=seed
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        frame = _as_model_frame(X)
        labels = production_day_labels(y)
        self.classifier.fit(frame, labels, categorical_feature=list(CATEGORICAL_FEATURES))

        producing = labels.to_numpy().astype(bool)
        if not producing.any():
            raise ValueError("training data contains no production day")
        self.profile.fit(
            frame[producing], y[producing], categorical_feature=list(CATEGORICAL_FEATURES)
        )

    def predict_production_probability(self, X: pd.DataFrame) -> np.ndarray:
        """P(production day), averaged within each day so it is one decision per day."""
        raw = np.asarray(self.classifier.predict_proba(_as_model_frame(X)), dtype=float)
        series = pd.Series(raw[:, 1], index=X.index)
        if DAY_LEVEL not in (series.index.names or []):
            # Serving shape: `build_day_features` returns one day with a plain
            # index, so the whole frame is the day to decide about.
            return np.full(len(series), float(series.mean()))
        return np.asarray(series.groupby(level=DAY_LEVEL).transform("mean"), dtype=float)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        probability = self.predict_production_probability(X)
        profile = np.asarray(self.profile.predict(_as_model_frame(X)), dtype=float)
        return np.asarray(np.clip(probability * profile, 0.0, None), dtype=float)


def fit_two_stage(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    params: dict[str, Any] | None = None,
    seed: int = 42,
) -> TwoStageForecaster:
    """Fit stage 4."""
    model = TwoStageForecaster(params=params, seed=seed)
    model.fit(X, y)
    return model
