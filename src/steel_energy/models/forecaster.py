"""What a forecast model is, and how it reaches the backtest.

Every ladder stage implements :class:`Forecaster` and reaches the M2
rolling-origin harness through :func:`as_predict_fn`. That is the only bridge:
a model never builds its own features, so training and serving cannot drift
apart (CLAUDE.md rule #6).
"""

from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

from steel_energy.evaluation.backtest import PredictFn
from steel_energy.features.build import build_day_features


@runtime_checkable
class Forecaster(Protocol):
    """A fitted model that maps a feature frame to one value per row."""

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None: ...

    def predict(self, X: pd.DataFrame) -> np.ndarray: ...


def as_predict_fn(
    model: Forecaster,
    *,
    holidays: set[pd.Timestamp],
    schedule_table: pd.DataFrame,
) -> PredictFn:
    """Wrap a fitted ``model`` as a ``PredictFn`` for ``rolling_origin_forecast``."""

    def predict_fn(history: pd.DataFrame, target_day: pd.Timestamp) -> np.ndarray:
        features = build_day_features(
            history, target_day, holidays=holidays, schedule_table=schedule_table
        )
        return np.asarray(model.predict(features), dtype=float)

    return predict_fn
