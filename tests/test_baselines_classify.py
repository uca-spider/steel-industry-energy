"""Task-B classification baselines."""

import pandas as pd

from steel_energy.models.baselines_classify import (
    deviating_day_mask,
    majority_class,
    schedule_rule,
    schedule_rule_with_holidays,
)
from steel_energy.models.schedule import build_schedule_table

SLOTS = 96
START = pd.Timestamp("2018-03-01")  # a Thursday
HOLIDAY = pd.Timestamp("2018-03-05")  # a Monday, used as a synthetic holiday


def _label(day: pd.Timestamp, slot: int) -> str:
    name = day.day_name()
    if name == "Sunday":
        return "Light_Load"
    if name == "Saturday":
        return "Medium_Load"
    return "Maximum_Load" if slot >= 32 else "Light_Load"


def _make_frame(n_days: int = 21) -> pd.DataFrame:
    rows = [
        {
            "operational_day": START + pd.Timedelta(days=offset),
            "slot": slot,
            "Load_Type": _label(START + pd.Timedelta(days=offset), slot),
        }
        for offset in range(n_days)
        for slot in range(SLOTS)
    ]
    return pd.DataFrame(rows)


def test_majority_class_is_constant() -> None:
    frame = _make_frame(3)
    predicted = majority_class(frame)

    assert predicted.tolist() == ["Light_Load"] * len(frame)
    assert predicted.index.equals(frame.index)


def test_schedule_rule_reproduces_training_pattern() -> None:
    frame = _make_frame()
    table = build_schedule_table(frame)

    predicted = schedule_rule(frame, table)

    assert (predicted == frame["Load_Type"]).all()


def test_holiday_variant_differs_on_a_holiday() -> None:
    frame = _make_frame()
    table = build_schedule_table(frame)
    holiday_rows = frame[frame["operational_day"] == HOLIDAY]

    plain = schedule_rule(holiday_rows, table)
    with_holiday = schedule_rule_with_holidays(holiday_rows, table, {HOLIDAY})

    assert plain.loc[holiday_rows.index[40]] == "Maximum_Load"
    assert (with_holiday == "Light_Load").all()


def test_deviating_day_mask_flags_whole_day() -> None:
    frame = _make_frame(2)
    y_pred = frame["Load_Type"].copy()
    y_pred.iloc[10] = "Medium_Load"  # one wrong interval on the first day

    mask = deviating_day_mask(frame, y_pred)

    first_day = frame["operational_day"] == START
    assert mask[first_day].all()
    assert not mask[~first_day].any()
