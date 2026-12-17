"""Ladder stage 3: keep the calendar rule where it works, correct it where it does not.

design.md's stage 3 for Task B. It is the only stage that can improve hard days
while provably leaving ordinary days untouched, which is the shape of the M4 gate.
"""

import numpy as np
import pandas as pd
import pytest

from steel_energy.evaluation.backtest import SLOTS_PER_DAY
from steel_energy.features.classify import build_classify_matrix
from steel_energy.models.baselines_classify import schedule_rule_with_holidays
from steel_energy.models.classify_corrected import fit_corrected
from steel_energy.models.schedule import build_schedule_table

START = pd.Timestamp("2018-03-05")  # a Monday
DEVIATING_WEEKDAY = 4  # Fridays idle in the fixture


def _label(slot: int, deviating: bool) -> str:
    if deviating:
        return "Light_Load"
    if slot < 32:
        return "Light_Load"
    return "Medium_Load" if slot < 64 else "Maximum_Load"


def _frame(n_days: int = 35, *, with_deviating: bool = True) -> pd.DataFrame:
    rows = []
    for offset in range(n_days):
        day = START + pd.Timedelta(days=offset)
        deviating = with_deviating and day.day_of_week == DEVIATING_WEEKDAY
        for slot in range(SLOTS_PER_DAY):
            label = _label(slot, deviating)
            usage = {"Light_Load": 3.0, "Medium_Load": 30.0, "Maximum_Load": 70.0}[label]
            rows.append(
                {
                    "timestamp": day + pd.Timedelta(minutes=15 * (slot + 1)),
                    "operational_day": day,
                    "slot": slot,
                    "NSM": slot * 900,
                    "Usage_kWh": usage,
                    "CO2(tCO2)": usage * 0.0004,
                    "Lagging_Current_Reactive.Power_kVarh": 2.0 + slot,
                    "Leading_Current_Reactive_Power_kVarh": 0.5,
                    "Lagging_Current_Power_Factor": 70.0,
                    "Leading_Current_Power_Factor": 100.0,
                    "Load_Type": label,
                }
            )
    return pd.DataFrame(rows)


#: The schedule table is built from the ordinary-day frame, so the rule is
#: genuinely wrong on the deviating days rather than having learned them.
ORDINARY_TABLE = build_schedule_table(_frame(with_deviating=False))


def _setup(with_deviating: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    df = _frame(with_deviating=with_deviating)
    X, y = build_classify_matrix(df, holidays=set(), schedule_table=ORDINARY_TABLE, variant="B2")
    rule = schedule_rule_with_holidays(df, ORDINARY_TABLE, set())
    return df, X, y, rule


def test_days_called_ordinary_keep_the_schedule_prediction_untouched() -> None:
    """The guarantee stage 3 actually offers: it never alters a day it judges ordinary.

    The plan asked for something stronger -- train on a frame with deviating
    days, predict a frame with none, expect no change -- but that is
    unachievable with B2 features. The detector sees only the calendar, so a
    deviating Friday and an ordinary Friday are the same input; it must flag
    both or neither. What it can guarantee, and what design.md asks for, is
    that the rule survives wherever the detector says "ordinary".
    """
    df, X, y, rule = _setup()
    model = fit_corrected(X, y, operational_day=df["operational_day"], schedule_prediction=rule)

    flagged = model.predict_deviating_day(X, operational_day=df["operational_day"])
    predicted = model.predict(X, operational_day=df["operational_day"], schedule_prediction=rule)

    assert not flagged.all(), "the fixture must contain days judged ordinary"
    assert (predicted[~flagged] == rule.to_numpy()[~flagged]).all()


def test_a_detected_deviating_day_is_overwritten() -> None:
    df, X, y, rule = _setup()
    model = fit_corrected(X, y, operational_day=df["operational_day"], schedule_prediction=rule)

    predicted = model.predict(X, operational_day=df["operational_day"], schedule_prediction=rule)

    deviating = (df["operational_day"].dt.day_of_week == DEVIATING_WEEKDAY).to_numpy()
    changed = predicted != rule.to_numpy()
    assert changed[deviating].any(), "the deviating day was never corrected"
    assert not changed[~deviating].any(), "an ordinary day was altered"


def test_the_decision_is_one_per_day() -> None:
    df, X, y, rule = _setup()
    model = fit_corrected(X, y, operational_day=df["operational_day"], schedule_prediction=rule)

    flags = model.predict_deviating_day(X, operational_day=df["operational_day"])

    per_day = pd.Series(flags, index=df.index).groupby(df["operational_day"]).nunique()
    assert (per_day == 1).all(), "a day was half-corrected"


def test_training_without_a_single_deviating_day_raises() -> None:
    df, X, y, rule = _setup(with_deviating=False)

    with pytest.raises(ValueError, match="deviating"):
        fit_corrected(X, y, operational_day=df["operational_day"], schedule_prediction=rule)


def test_predictions_are_valid_load_types() -> None:
    df, X, y, rule = _setup()
    model = fit_corrected(X, y, operational_day=df["operational_day"], schedule_prediction=rule)

    predicted = model.predict(X, operational_day=df["operational_day"], schedule_prediction=rule)

    assert set(np.unique(predicted)) <= set(np.unique(y.to_numpy()))
