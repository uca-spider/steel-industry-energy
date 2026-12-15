"""The one feature builder used by both training and serving (CLAUDE.md rule 6)."""

import pandas as pd
import pytest

from steel_energy.evaluation.backtest import forecast_time
from steel_energy.features.build import (
    FEATURE_COLUMNS,
    build_day_features,
    build_training_matrix,
)
from steel_energy.models.schedule import build_schedule_table

SLOTS = 96
START = pd.Timestamp("2018-03-01")


def _processed(n_days: int = 30) -> pd.DataFrame:
    rows = []
    for offset in range(n_days):
        day = START + pd.Timedelta(days=offset)
        producing = day.day_name() not in ("Saturday", "Sunday")
        for slot in range(SLOTS):
            usage = (60.0 + slot) if producing and slot >= 24 else 3.0
            rows.append(
                {
                    "timestamp": day + pd.Timedelta(minutes=15 * (slot + 1)),
                    "operational_day": day,
                    "slot": slot,
                    "Usage_kWh": usage,
                    "CO2(tCO2)": usage * 0.0005,
                    "Lagging_Current_Reactive.Power_kVarh": 2.0 + slot,
                    "Leading_Current_Reactive_Power_kVarh": 0.5,
                    "Lagging_Current_Power_Factor": 70.0,
                    "Leading_Current_Power_Factor": 100.0,
                    "Load_Type": "Maximum_Load" if usage > 10 else "Light_Load",
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def schedule_table() -> pd.DataFrame:
    return build_schedule_table(_processed(28))


@pytest.fixture
def calendars(schedule_table: pd.DataFrame) -> dict[str, object]:
    return {"holidays": set(), "schedule_table": schedule_table}


def test_column_order_is_fixed(calendars: dict[str, object]) -> None:
    df = _processed()
    target = START + pd.Timedelta(days=20)

    features = build_day_features(df, target, **calendars)  # type: ignore[arg-type]

    assert list(features.columns) == list(FEATURE_COLUMNS)
    assert len(features) == SLOTS


def test_training_matrix_has_96_rows_per_day(calendars: dict[str, object]) -> None:
    df = _processed()
    days = pd.DatetimeIndex([START + pd.Timedelta(days=offset) for offset in range(20, 30)])

    X, y = build_training_matrix(df, days, **calendars)  # type: ignore[arg-type]

    assert len(X) == 10 * SLOTS
    assert len(y) == 10 * SLOTS
    assert X.index.names == ["operational_day", "slot"]
    assert list(X.columns) == list(FEATURE_COLUMNS)


def test_y_is_the_target_days_actual_usage(calendars: dict[str, object]) -> None:
    df = _processed()
    target = START + pd.Timedelta(days=25)

    _, y = build_training_matrix(df, pd.DatetimeIndex([target]), **calendars)  # type: ignore[arg-type]

    expected = df[df["operational_day"] == target].sort_values("slot")["Usage_kWh"]
    assert y.to_numpy().tolist() == expected.to_numpy().tolist()


def test_training_and_serving_agree(calendars: dict[str, object]) -> None:
    """The training matrix must be built by the same call serving makes."""
    df = _processed()
    target = START + pd.Timedelta(days=25)

    served = build_day_features(df[df["timestamp"] <= forecast_time(target)], target, **calendars)  # type: ignore[arg-type]
    trained, _ = build_training_matrix(df, pd.DatetimeIndex([target]), **calendars)  # type: ignore[arg-type]

    trained.index = served.index
    pd.testing.assert_frame_equal(served, trained)
