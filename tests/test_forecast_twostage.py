"""Ladder stage 4: P(the plant runs tomorrow) x the load profile if it does.

design.md names this as the answer to the prototype's largest error source --
the model mispredicting whether the plant operates at all, Sunday 11 Nov 2018
being the example. A single regressor hedges: it splits the difference
between an idle day and a producing one and is badly wrong on both.
"""

import numpy as np
import pandas as pd

from steel_energy.evaluation.backtest import SLOTS_PER_DAY
from steel_energy.features.build import build_day_features, build_training_matrix
from steel_energy.models.forecast_lgbm import _as_model_frame
from steel_energy.models.forecast_twostage import fit_two_stage
from steel_energy.models.schedule import build_schedule_table

START = pd.Timestamp("2018-03-05")  # a Monday


def _usage(day: pd.Timestamp, slot: int) -> float:
    """Sundays idle, every other day produces."""
    if day.day_name() == "Sunday":
        return 3.0
    return 3.0 if slot < 24 else 70.0


def _processed(n_days: int = 84) -> pd.DataFrame:
    rows = [
        {
            "timestamp": START + pd.Timedelta(days=offset, minutes=15 * (slot + 1)),
            "operational_day": START + pd.Timedelta(days=offset),
            "slot": slot,
            "Usage_kWh": _usage(START + pd.Timedelta(days=offset), slot),
            "Lagging_Current_Reactive.Power_kVarh": 2.0,
            "Leading_Current_Reactive_Power_kVarh": 0.5,
            "Lagging_Current_Power_Factor": 70.0,
            "Leading_Current_Power_Factor": 100.0,
            "Load_Type": "Maximum_Load"
            if _usage(START + pd.Timedelta(days=offset), slot) > 10
            else "Light_Load",
        }
        for offset in range(n_days)
        for slot in range(SLOTS_PER_DAY)
    ]
    return pd.DataFrame(rows)


def _matrix(df: pd.DataFrame, first: int, last: int) -> tuple[pd.DataFrame, pd.Series]:
    days = pd.DatetimeIndex([START + pd.Timedelta(days=offset) for offset in range(first, last)])
    return build_training_matrix(df, days, holidays=set(), schedule_table=build_schedule_table(df))


def test_idle_day_prediction_collapses_towards_zero() -> None:
    df = _processed()
    X_train, y_train = _matrix(df, 21, 70)
    X_val, _ = _matrix(df, 70, 84)

    model = fit_two_stage(X_train, y_train)
    predicted = pd.Series(model.predict(X_val), index=X_val.index)

    by_day = predicted.groupby(level="operational_day").sum()
    sundays = [day for day in by_day.index if day.day_name() == "Sunday"]
    weekdays = [day for day in by_day.index if day.day_name() not in ("Sunday", "Saturday")]

    assert by_day[sundays].mean() < 0.2 * by_day[weekdays].mean()


def test_production_probability_is_constant_within_a_day() -> None:
    df = _processed()
    X_train, y_train = _matrix(df, 21, 70)
    X_val, _ = _matrix(df, 70, 84)

    model = fit_two_stage(X_train, y_train)
    probability = pd.Series(model.predict_production_probability(X_val), index=X_val.index)

    assert (probability.groupby(level="operational_day").nunique() == 1).all()


def test_the_gate_overrides_a_profile_model_that_only_saw_working_days() -> None:
    """The mechanism: the profile model never sees an idle day, so the gate
    is the only thing that can bring an idle prediction down.

    This is what stage 4 buys. Whether it also lowers MAE is an empirical
    question settled on the real validation split, not asserted here: under
    MAE the optimal point forecast is the conditional *median*, while the
    product P(produce) x profile is a conditional *mean*, so the two can
    disagree. See the ledger ruling for Task 8.
    """
    df = _processed()
    X_train, y_train = _matrix(df, 21, 70)
    X_val, _ = _matrix(df, 70, 84)

    model = fit_two_stage(X_train, y_train)
    probability = pd.Series(model.predict_production_probability(X_val), index=X_val.index)
    raw_profile = pd.Series(model.profile.predict(_as_model_frame(X_val)), index=X_val.index)
    gated = pd.Series(model.predict(X_val), index=X_val.index)

    sunday_rows = [day.day_name() == "Sunday" for day in X_val.index.get_level_values(0)]
    working_slots = X_val.index.get_level_values(1) >= 24
    idle_working_slots = pd.Series(sunday_rows, index=X_val.index) & working_slots

    # The profile model, having only seen working days, still predicts a high
    # load for these slots; the gate is what collapses them.
    assert raw_profile[idle_working_slots].mean() > 50.0
    assert probability[idle_working_slots].mean() < 0.1
    assert gated[idle_working_slots].mean() < 10.0


def test_predictions_are_never_negative() -> None:
    df = _processed()
    X_train, y_train = _matrix(df, 21, 70)
    X_val, _ = _matrix(df, 70, 84)

    predictions = fit_two_stage(X_train, y_train).predict(X_val)

    assert (np.asarray(predictions) >= 0).all()


def test_a_single_day_frame_without_a_day_level_is_one_decision() -> None:
    """At serving time `build_day_features` returns one day with a plain index.

    The gate has to recognise that frame as a single day rather than look for a
    MultiIndex level that is not there.
    """
    df = _processed()
    X_train, y_train = _matrix(df, 21, 70)
    model = fit_two_stage(X_train, y_train)

    sunday = START + pd.Timedelta(days=76)  # offset 76 from a Monday is a Sunday
    assert sunday.day_name() == "Sunday"
    day_features = build_day_features(
        df, sunday, holidays=set(), schedule_table=build_schedule_table(df)
    )

    probability = model.predict_production_probability(day_features)

    assert len(probability) == SLOTS_PER_DAY
    assert len(set(probability.round(12))) == 1
