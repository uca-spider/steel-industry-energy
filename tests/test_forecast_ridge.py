"""Ladder stage 1: Ridge on one-hot slot and day-of-week."""

import numpy as np
import pandas as pd

from steel_energy.evaluation.backtest import SLOTS_PER_DAY
from steel_energy.evaluation.metrics import mae
from steel_energy.features.build import build_training_matrix
from steel_energy.models.forecast_ridge import fit_ridge
from steel_energy.models.schedule import build_schedule_table

START = pd.Timestamp("2018-03-01")


def _slot_profile(slot: int) -> float:
    """A fixed daily shape: idle at night, ramping through the working day."""
    if slot < 24:
        return 3.0
    return 20.0 + 0.8 * (slot - 24)


def _processed(n_days: int = 60) -> pd.DataFrame:
    rows = [
        {
            "timestamp": START + pd.Timedelta(days=offset, minutes=15 * (slot + 1)),
            "operational_day": START + pd.Timedelta(days=offset),
            "slot": slot,
            "Usage_kWh": _slot_profile(slot),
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


def _matrix(df: pd.DataFrame, first: int, last: int) -> tuple[pd.DataFrame, pd.Series]:
    days = pd.DatetimeIndex([START + pd.Timedelta(days=offset) for offset in range(first, last)])
    table = build_schedule_table(df)
    return build_training_matrix(df, days, holidays=set(), schedule_table=table)


def test_ridge_learns_a_slot_profile() -> None:
    df = _processed()
    X_train, y_train = _matrix(df, 20, 50)
    X_val, y_val = _matrix(df, 50, 60)

    model = fit_ridge(X_train, y_train)
    predictions = model.predict(X_val)

    assert mae(y_val, predictions) < 1.0


def test_imputation_is_fitted_on_training_only() -> None:
    """A NaN lag must be filled from the training median, not the serving batch."""
    df = _processed()
    X_train, y_train = _matrix(df, 20, 50)
    model = fit_ridge(X_train, y_train)

    training_median = float(X_train["usage_lag_14d"].median())
    row = X_train.iloc[[0]].copy()

    row_with_nan = row.copy()
    row_with_nan.loc[:, "usage_lag_14d"] = np.nan
    row_with_median = row.copy()
    row_with_median.loc[:, "usage_lag_14d"] = training_median

    assert model.predict(row_with_nan)[0] == model.predict(row_with_median)[0]


def test_ridge_is_reproducible() -> None:
    df = _processed()
    X_train, y_train = _matrix(df, 20, 50)
    X_val, _ = _matrix(df, 50, 55)

    first = fit_ridge(X_train, y_train).predict(X_val)
    second = fit_ridge(X_train, y_train).predict(X_val)

    np.testing.assert_array_equal(first, second)
