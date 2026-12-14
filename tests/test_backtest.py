import numpy as np
import pandas as pd
import pytest

from steel_energy.evaluation.backtest import (
    SLOTS_PER_DAY,
    forecast_time,
    rolling_origin_forecast,
)


def make_frame(start: str = "2018-01-01", n_days: int = 5) -> pd.DataFrame:
    """Synthetic frame: value encodes day index and slot."""
    days = pd.date_range(start, periods=n_days, freq="D")
    rows = []
    for day_index, day in enumerate(days):
        for slot in range(96):
            rows.append(
                {
                    "timestamp": day + pd.Timedelta(minutes=15 * (slot + 1)),
                    "operational_day": day,
                    "slot": slot,
                    "Usage_kWh": float(day_index * 100 + slot),
                }
            )
    return pd.DataFrame(rows)


def test_forecast_time_is_2345_of_previous_day() -> None:
    assert forecast_time(pd.Timestamp("2018-09-01")) == pd.Timestamp("2018-08-31 23:45")


def test_history_never_exceeds_forecast_time() -> None:
    df = make_frame(n_days=5)
    days = pd.DatetimeIndex(pd.date_range("2018-01-03", periods=3, freq="D"))
    seen: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    def recorder(history: pd.DataFrame, target_day: pd.Timestamp) -> np.ndarray:
        seen.append((target_day, history["timestamp"].max()))
        assert (history["operational_day"] != target_day).all()
        return np.zeros(96)

    rolling_origin_forecast(df, days, recorder)

    assert len(seen) == 3
    for target_day, max_ts in seen:
        assert max_ts <= forecast_time(target_day)


def test_returns_96_rows_per_day_with_true_values_aligned() -> None:
    df = make_frame(n_days=5)
    days = pd.DatetimeIndex(pd.date_range("2018-01-03", periods=2, freq="D"))

    def zeros(_history: pd.DataFrame, _target_day: pd.Timestamp) -> np.ndarray:
        return np.zeros(96)

    out = rolling_origin_forecast(df, days, zeros)

    assert len(out) == 192
    assert list(out.columns) == ["operational_day", "slot", "y_true", "y_pred"]
    expected = df[df["operational_day"].isin(days)].sort_values(["operational_day", "slot"])
    assert list(out["y_true"]) == list(expected["Usage_kWh"])


def test_predict_fn_returning_wrong_length_raises() -> None:
    df = make_frame(n_days=5)
    days = pd.DatetimeIndex(["2018-01-03"])

    def too_short(_history: pd.DataFrame, _target_day: pd.Timestamp) -> np.ndarray:
        return np.zeros(10)

    with pytest.raises(ValueError):
        rolling_origin_forecast(df, days, too_short)


def test_history_carries_no_banned_column() -> None:
    """The harness enforces the column dimension of rule 2, not just time."""
    df = make_frame(n_days=3)
    df["CO2(tCO2)"] = 1e9
    df["Load_Type"] = "Maximum_Load"
    df["Lagging_Current_Power_Factor"] = 70.0
    seen: list[set[str]] = []

    def spy(history: pd.DataFrame, target_day: pd.Timestamp) -> np.ndarray:
        seen.append(set(history.columns))
        return np.zeros(SLOTS_PER_DAY)

    rolling_origin_forecast(df, pd.DatetimeIndex([pd.Timestamp("2018-01-03")]), spy)

    assert seen
    for columns in seen:
        assert "CO2(tCO2)" not in columns
        assert "Load_Type" not in columns
        # Legal-as-a-lag columns still come through.
        assert "Lagging_Current_Power_Factor" in columns
        assert "Usage_kWh" in columns


def test_duplicated_slot_in_actuals_raises() -> None:
    """96 rows is not enough: they must be slots 0..95 exactly."""
    df = make_frame(n_days=3)
    target = pd.Timestamp("2018-01-03")
    day_rows = df["operational_day"] == target
    first_index = df.index[day_rows][0]
    df.loc[first_index, "slot"] = 1  # now slot 1 twice, slot 0 missing

    with pytest.raises(ValueError, match="slots 0-95"):
        rolling_origin_forecast(
            df, pd.DatetimeIndex([target]), lambda h, d: np.zeros(SLOTS_PER_DAY)
        )
