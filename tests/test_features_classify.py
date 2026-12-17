"""The Task B feature builder.

Task B's column contract differs from Task A's: the label is measured at the
same interval as the electrical readings, so B1 may read them for the interval
being classified. B2 is day-ahead and may read the calendar only. `CO2(tCO2)`
is banned in both (docs/design.md, "Kontrak data").
"""

from typing import cast

import pandas as pd
import pytest

from steel_energy.evaluation.backtest import SLOTS_PER_DAY
from steel_energy.features.classify import (
    CLASSIFY_CALENDAR_COLUMNS,
    CLASSIFY_ELECTRICAL_COLUMNS,
    Variant,
    build_classify_matrix,
)
from steel_energy.models.schedule import build_schedule_table

START = pd.Timestamp("2018-03-05")  # a Monday


def _processed(n_days: int = 14) -> pd.DataFrame:
    rows = []
    for offset in range(n_days):
        day = START + pd.Timedelta(days=offset)
        for slot in range(SLOTS_PER_DAY):
            usage = 3.0 if slot < 24 else 60.0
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
                    "Load_Type": "Maximum_Load" if usage > 10 else "Light_Load",
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return _processed()


def _build(df: pd.DataFrame, variant: str) -> tuple[pd.DataFrame, pd.Series]:
    return build_classify_matrix(
        df,
        holidays=set(),
        schedule_table=build_schedule_table(df),
        variant=cast("Variant", variant),
    )


def test_b2_exposes_only_calendar_columns(frame: pd.DataFrame) -> None:
    X, _ = _build(frame, "B2")

    assert set(X.columns) == set(CLASSIFY_CALENDAR_COLUMNS)


def test_b1_adds_the_same_interval_electrical_columns(frame: pd.DataFrame) -> None:
    X, _ = _build(frame, "B1")

    assert set(X.columns) == set(CLASSIFY_CALENDAR_COLUMNS) | set(CLASSIFY_ELECTRICAL_COLUMNS)
    pd.testing.assert_series_equal(
        X["Usage_kWh"].reset_index(drop=True),
        frame["Usage_kWh"].reset_index(drop=True),
        check_names=False,
    )


@pytest.mark.parametrize("variant", ["B1", "B2"])
def test_neither_variant_exposes_co2(frame: pd.DataFrame, variant: str) -> None:
    X, _ = _build(frame, variant)

    assert "CO2(tCO2)" not in X.columns


def test_the_target_is_the_actual_load_type(frame: pd.DataFrame) -> None:
    _, y = _build(frame, "B2")

    assert y.tolist() == frame["Load_Type"].tolist()


def test_rows_are_preserved_one_for_one(frame: pd.DataFrame) -> None:
    X, y = _build(frame, "B1")

    assert len(X) == len(frame)
    assert X.index.equals(frame.index)
    assert y.index.equals(frame.index)


def test_an_unknown_variant_is_rejected(frame: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="B1"):
        _build(frame, "B3")
