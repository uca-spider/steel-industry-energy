"""Per-row anti-leakage verification (CLAUDE.md rule #2).

This file is the one CLAUDE.md names explicitly. It checks, row by row, that
nothing a forecast model is handed could have been unknown at 23:45 of D-1,
and that the banned columns cannot influence a prediction:

- every history row a ``PredictFn`` receives has ``timestamp`` <= 23:45 of D-1;
- ``CO2(tCO2)``, the kVarh columns, the power-factor columns and the actual
  ``Load_Type`` can be replaced with nonsense without changing any forecast;
- the locked test period cannot be read without an explicit unlock.

Later milestones extend this file as the feature builder grows; for now it
pins what the M2 harness and baselines guarantee.
"""

from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from steel_energy.config import load_data_config
from steel_energy.evaluation.backtest import (
    SLOTS_PER_DAY,
    forecast_time,
    rolling_origin_forecast,
)
from steel_energy.evaluation.splits import (
    SPLIT_RANGES,
    Split,
    operational_days,
    select_split,
)
from steel_energy.models.baselines_forecast import average_profile, last_week, yesterday

BANNED_FOR_FORECAST = (
    "CO2(tCO2)",
    "Lagging_Current_Reactive.Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh",
    "Lagging_Current_Power_Factor",
    "Leading_Current_Power_Factor",
    "Load_Type",
)

FORECASTERS = (yesterday, last_week, average_profile)


def _processed() -> pd.DataFrame:
    cfg = load_data_config()
    path = cfg.processed_dir / "steel.parquet"
    if not path.is_file():
        pytest.skip(f"{path} is absent; run `steel ingest` to check leakage on real data")
    return pd.read_parquet(path)


def _synthetic(start: str = "2018-08-01", end: str = "2018-09-30") -> pd.DataFrame:
    rows = []
    for day in pd.date_range(start, end, freq="D"):
        for slot in range(SLOTS_PER_DAY):
            rows.append(
                {
                    "timestamp": day + pd.Timedelta(minutes=15 * (slot + 1)),
                    "operational_day": day,
                    "slot": slot,
                    "Usage_kWh": 10.0 + slot + day.day_of_week,
                    "CO2(tCO2)": 0.01 * slot,
                    "Lagging_Current_Reactive.Power_kVarh": 2.0 + slot,
                    "Leading_Current_Reactive_Power_kVarh": 0.5,
                    "Lagging_Current_Power_Factor": 70.0,
                    "Leading_Current_Power_Factor": 100.0,
                    "Load_Type": "Light_Load",
                }
            )
    return pd.DataFrame(rows)


def test_every_history_row_predates_the_forecast_time() -> None:
    """Row by row, on the real validation split: nothing is from the future."""
    df = _processed()
    usable = df[df["operational_day"] <= SPLIT_RANGES[Split.VAL][1]]
    days = operational_days(select_split(df, Split.VAL))
    assert len(days) == 30

    seen: list[tuple[pd.Timestamp, int]] = []

    def spy(history: pd.DataFrame, target_day: pd.Timestamp) -> np.ndarray:
        cutoff = forecast_time(target_day)
        late = history["timestamp"] > cutoff
        assert not late.any(), (
            f"{int(late.sum())} history rows for {target_day.date()} are after {cutoff}"
        )
        # The interval ending at 00:00 of D is still running at 23:45 of D-1.
        assert not (
            (history["operational_day"] == target_day - pd.Timedelta(days=1))
            & (history["slot"] == SLOTS_PER_DAY - 1)
        ).any()
        seen.append((pd.Timestamp(target_day), len(history)))
        return np.zeros(SLOTS_PER_DAY)

    rolling_origin_forecast(usable, days, spy)

    assert len(seen) == 30
    # History grows by exactly one day of intervals per origin.
    sizes = [size for _, size in seen]
    steps = {later - earlier for earlier, later in pairwise(sizes)}
    assert steps == {SLOTS_PER_DAY}


def test_forecast_baselines_ignore_every_banned_column() -> None:
    """Poisoning the banned columns cannot move a single forecast."""
    clean = _synthetic()
    poisoned = clean.copy()
    for column in BANNED_FOR_FORECAST:
        poisoned[column] = "POISON" if column == "Load_Type" else 1e9

    target_day = pd.Timestamp("2018-09-30")
    history_clean = clean[clean["timestamp"] <= forecast_time(target_day)]
    history_poisoned = poisoned[poisoned["timestamp"] <= forecast_time(target_day)]

    for predict_fn in FORECASTERS:
        np.testing.assert_array_equal(
            predict_fn(history_clean, target_day),
            predict_fn(history_poisoned, target_day),
        )


def test_committed_schedule_table_exposes_no_banned_column() -> None:
    """The tariff-period table is calendar-only: season, day type, slot, label."""
    cfg = load_data_config()
    if not Path(cfg.schedule_path).is_file():
        pytest.skip(f"{cfg.schedule_path} is absent")

    columns = set(pd.read_csv(cfg.schedule_path).columns)

    assert columns == {"winter", "day_type", "slot", "Load_Type"}
    assert columns.isdisjoint(set(BANNED_FOR_FORECAST) - {"Load_Type"})


def test_the_locked_test_period_cannot_be_read_by_accident() -> None:
    df = _synthetic(start="2018-09-01", end="2018-10-31")

    with pytest.raises(PermissionError, match="locked"):
        select_split(df, Split.TEST)

    unlocked = select_split(df, Split.TEST, unlock_test=True)
    assert unlocked["operational_day"].min() == pd.Timestamp("2018-10-01")
