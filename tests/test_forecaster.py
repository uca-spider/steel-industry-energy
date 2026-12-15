"""The bridge from a fitted model to the M2 backtest harness."""

import numpy as np
import pandas as pd

from steel_energy.evaluation.backtest import SLOTS_PER_DAY, rolling_origin_forecast
from steel_energy.features.build import FEATURE_COLUMNS
from steel_energy.models.forecaster import as_predict_fn
from steel_energy.models.schedule import build_schedule_table

START = pd.Timestamp("2018-03-01")


class _ConstantModel:
    """Predicts a fixed value; records the features it was handed."""

    def __init__(self, value: float = 7.0) -> None:
        self.value = value
        self.seen: list[pd.DataFrame] = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        return None

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self.seen.append(X)
        return np.full(len(X), self.value)


def _processed(n_days: int = 20) -> pd.DataFrame:
    rows = [
        {
            "timestamp": START + pd.Timedelta(days=offset, minutes=15 * (slot + 1)),
            "operational_day": START + pd.Timedelta(days=offset),
            "slot": slot,
            "Usage_kWh": 50.0 if slot >= 24 else 3.0,
            "Lagging_Current_Reactive.Power_kVarh": 2.0,
            "Leading_Current_Reactive_Power_kVarh": 0.5,
            "Lagging_Current_Power_Factor": 70.0,
            "Leading_Current_Power_Factor": 100.0,
            "Load_Type": "Maximum_Load" if slot >= 24 else "Light_Load",
        }
        for offset in range(n_days)
        for slot in range(SLOTS_PER_DAY)
    ]
    return pd.DataFrame(rows)


def test_as_predict_fn_runs_through_the_backtest() -> None:
    df = _processed()
    table = build_schedule_table(df)
    model = _ConstantModel(value=7.0)
    days = pd.DatetimeIndex([START + pd.Timedelta(days=offset) for offset in (17, 18, 19)])

    predict_fn = as_predict_fn(model, holidays=set(), schedule_table=table)
    scored = rolling_origin_forecast(df, days, predict_fn)

    assert len(scored) == 3 * SLOTS_PER_DAY
    assert (scored["y_pred"] == 7.0).all()


def test_as_predict_fn_hands_the_model_the_declared_features() -> None:
    df = _processed()
    table = build_schedule_table(df)
    model = _ConstantModel()

    predict_fn = as_predict_fn(model, holidays=set(), schedule_table=table)
    predict_fn(df, START + pd.Timedelta(days=19))

    assert len(model.seen) == 1
    assert list(model.seen[0].columns) == list(FEATURE_COLUMNS)
    assert len(model.seen[0]) == SLOTS_PER_DAY
