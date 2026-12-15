"""Day-D calendar features.

Everything here is known before the forecast time by definition: a calendar
needs no measurement data at all, which is why these features are the only
ones that describe day D itself rather than days before it.
"""

import pandas as pd
import pytest

from steel_energy.features.calendar import CALENDAR_COLUMNS, calendar_features
from steel_energy.models.schedule import build_schedule_table

SLOTS = 96


@pytest.fixture
def schedule_table() -> pd.DataFrame:
    """A table covering both seasons and all three day types."""
    rows = []
    for day in pd.date_range("2018-01-01", "2018-12-31", freq="D"):
        for slot in range(SLOTS):
            if day.day_name() == "Sunday":
                label = "Light_Load"
            elif day.day_name() == "Saturday":
                label = "Medium_Load"
            else:
                label = "Maximum_Load" if slot >= 32 else "Light_Load"
            rows.append({"operational_day": day, "slot": slot, "Load_Type": label})
    return build_schedule_table(pd.DataFrame(rows))


def test_returns_96_rows_with_the_declared_columns(schedule_table: pd.DataFrame) -> None:
    result = calendar_features(
        pd.Timestamp("2018-06-13"), holidays=set(), schedule_table=schedule_table
    )

    assert result.shape == (SLOTS, len(CALENDAR_COLUMNS))
    assert list(result.columns) == list(CALENDAR_COLUMNS)


def test_slot_runs_0_to_95(schedule_table: pd.DataFrame) -> None:
    result = calendar_features(
        pd.Timestamp("2018-06-13"), holidays=set(), schedule_table=schedule_table
    )

    assert result["slot"].tolist() == list(range(SLOTS))
    assert result.index.tolist() == list(range(SLOTS))


def test_holiday_is_flagged_and_switches_the_tariff_period(schedule_table: pd.DataFrame) -> None:
    holiday = pd.Timestamp("2018-06-06")  # a Wednesday; Memorial Day in Korea

    plain = calendar_features(holiday, holidays=set(), schedule_table=schedule_table)
    flagged = calendar_features(holiday, holidays={holiday}, schedule_table=schedule_table)

    assert not plain["is_holiday"].any()
    assert flagged["is_holiday"].all()
    # A holiday behaves like a Sunday, so the weekday's Maximum_Load period goes away.
    assert plain.loc[40, "tariff_period"] == "Maximum_Load"
    assert (flagged["tariff_period"] == "Light_Load").all()


def test_winter_months_are_november_to_february(schedule_table: pd.DataFrame) -> None:
    for day, expected in [
        ("2018-01-15", True),
        ("2018-12-15", True),
        ("2018-06-15", False),
    ]:
        result = calendar_features(pd.Timestamp(day), holidays=set(), schedule_table=schedule_table)
        assert result["is_winter"].all() == expected, day


def test_day_of_week_is_monday_zero_and_weekend_is_flagged(schedule_table: pd.DataFrame) -> None:
    monday = calendar_features(
        pd.Timestamp("2018-06-11"), holidays=set(), schedule_table=schedule_table
    )
    sunday = calendar_features(
        pd.Timestamp("2018-06-17"), holidays=set(), schedule_table=schedule_table
    )

    assert (monday["day_of_week"] == 0).all()
    assert not monday["is_weekend"].any()
    assert (sunday["day_of_week"] == 6).all()
    assert sunday["is_weekend"].all()
