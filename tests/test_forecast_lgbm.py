"""Ladder stages 2 and 3: LightGBM with L1 loss, then quantile intervals."""

import numpy as np
import pandas as pd
import pytest

from steel_energy.evaluation.backtest import SLOTS_PER_DAY
from steel_energy.evaluation.metrics import interval_coverage, mae
from steel_energy.features.build import build_training_matrix
from steel_energy.models.forecast_lgbm import (
    DEFAULT_LGBM_PARAMS,
    QUANTILES,
    fit_lgbm,
    fit_quantile_lgbm,
)
from steel_energy.models.schedule import build_schedule_table

START = pd.Timestamp("2018-03-01")
RNG = np.random.default_rng(42)


def _usage(day: pd.Timestamp, slot: int, *, noise: float = 0.0) -> float:
    """Slot profile plus a weekday effect, so a tree has something to split on."""
    base = 3.0 if slot < 24 else 20.0 + 0.8 * (slot - 24) + 4.0 * day.day_of_week
    return float(base + noise)


def _processed(n_days: int = 70, *, noise_scale: float = 0.0) -> pd.DataFrame:
    rows = []
    for offset in range(n_days):
        day = START + pd.Timedelta(days=offset)
        for slot in range(SLOTS_PER_DAY):
            noise = float(RNG.normal(0.0, noise_scale)) if noise_scale else 0.0
            rows.append(
                {
                    "timestamp": day + pd.Timedelta(minutes=15 * (slot + 1)),
                    "operational_day": day,
                    "slot": slot,
                    "Usage_kWh": _usage(day, slot, noise=noise),
                    "Lagging_Current_Reactive.Power_kVarh": 2.0,
                    "Leading_Current_Reactive_Power_kVarh": 0.5,
                    "Lagging_Current_Power_Factor": 70.0,
                    "Leading_Current_Power_Factor": 100.0,
                    "Load_Type": "Maximum_Load" if slot >= 24 else "Light_Load",
                }
            )
    return pd.DataFrame(rows)


def _matrix(df: pd.DataFrame, first: int, last: int) -> tuple[pd.DataFrame, pd.Series]:
    days = pd.DatetimeIndex([START + pd.Timedelta(days=offset) for offset in range(first, last)])
    return build_training_matrix(df, days, holidays=set(), schedule_table=build_schedule_table(df))


def test_lgbm_beats_a_constant_predictor() -> None:
    df = _processed()
    X_train, y_train = _matrix(df, 20, 60)
    X_val, y_val = _matrix(df, 60, 70)

    model = fit_lgbm(X_train, y_train)

    constant = mae(y_val, np.full(len(y_val), float(y_train.mean())))
    assert mae(y_val, model.predict(X_val)) < constant


def test_lgbm_accepts_nan_lags_without_imputation() -> None:
    df = _processed()
    X_train, y_train = _matrix(df, 20, 60)
    X_train = X_train.copy()
    X_train["usage_lag_14d"] = np.nan

    model = fit_lgbm(X_train, y_train)
    predictions = model.predict(X_train)

    assert np.isfinite(predictions).all()


def test_seed_makes_fitting_reproducible() -> None:
    df = _processed()
    X_train, y_train = _matrix(df, 20, 60)
    X_val, _ = _matrix(df, 60, 65)

    first = fit_lgbm(X_train, y_train, seed=42).predict(X_val)
    second = fit_lgbm(X_train, y_train, seed=42).predict(X_val)

    np.testing.assert_array_equal(first, second)


def test_default_params_use_l1_loss() -> None:
    assert DEFAULT_LGBM_PARAMS["objective"] == "regression_l1"


# --- stage 3: quantiles ------------------------------------------------------


def test_quantiles_never_cross() -> None:
    df = _processed(noise_scale=6.0)
    X_train, y_train = _matrix(df, 20, 60)
    X_val, _ = _matrix(df, 60, 70)

    model = fit_quantile_lgbm(X_train, y_train)
    bands = model.predict_quantiles(X_val)

    assert (bands["p10"] <= bands["p50"]).all()
    assert (bands["p50"] <= bands["p90"]).all()


@pytest.mark.xfail(
    strict=True,
    reason=(
        "known defect: LightGBM quantile intervals are too narrow here. They cover "
        "~0.63 against a nominal 0.80, on this fixture and on the real validation "
        "split alike (reports/forecast_validation.json records 0.629167), so the M3 "
        "coverage gate is missed. Widening the band to hide this is not the fix; "
        "calibration is, and it is M5 work. strict=True so that the day coverage is "
        "fixed this test fails and forces the marker off."
    ),
)
def test_coverage_is_near_the_nominal_80_percent() -> None:
    df = _processed(noise_scale=6.0)
    X_train, y_train = _matrix(df, 20, 60)
    X_val, y_val = _matrix(df, 60, 70)

    model = fit_quantile_lgbm(X_train, y_train)
    bands = model.predict_quantiles(X_val)

    coverage = interval_coverage(y_val, bands["p10"], bands["p90"])
    assert 0.70 <= coverage <= 0.90


def test_the_measured_coverage_shortfall_is_pinned() -> None:
    """Pins today's real behaviour, so a calibration change is visible."""
    df = _processed(noise_scale=6.0)
    X_train, y_train = _matrix(df, 20, 60)
    X_val, y_val = _matrix(df, 60, 70)

    bands = fit_quantile_lgbm(X_train, y_train).predict_quantiles(X_val)

    coverage = interval_coverage(y_val, bands["p10"], bands["p90"])
    assert coverage == pytest.approx(0.628125, abs=0.02)


def test_predict_returns_the_median() -> None:
    df = _processed(noise_scale=6.0)
    X_train, y_train = _matrix(df, 20, 60)
    X_val, _ = _matrix(df, 60, 65)

    model = fit_quantile_lgbm(X_train, y_train)

    np.testing.assert_array_equal(
        model.predict(X_val), model.predict_quantiles(X_val)["p50"].to_numpy()
    )


def test_quantiles_are_the_design_levels() -> None:
    assert QUANTILES == (0.1, 0.5, 0.9)
