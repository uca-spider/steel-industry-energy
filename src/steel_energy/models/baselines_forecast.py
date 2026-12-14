"""Task-A forecast baselines: the bar every model has to clear.

Each function is a ``PredictFn`` for ``rolling_origin_forecast``: it receives
only history at or before 23:45 of D-1 and returns 96 values for day D. Because
the interval ending at 00:00 of D has not completed at the forecast time, slot
95 of D-1 is never in history; a baseline that needs it falls back to the most
recent completed observation of that same slot.
"""

import numpy as np
import pandas as pd

from steel_energy.evaluation.backtest import SLOTS_PER_DAY
from steel_energy.models.schedule import day_type

ONE_DAY = pd.Timedelta(days=1)
ONE_WEEK = pd.Timedelta(days=7)
DEFAULT_WEEKS = 4


def _day_profile(history: pd.DataFrame, day: pd.Timestamp) -> np.ndarray:
    """The 96-slot ``Usage_kWh`` profile of ``day``, with NaN for absent slots."""
    rows = history[history["operational_day"] == day]
    if rows.empty:
        raise ValueError(f"history has no data for source day {day.date()}")
    profile = np.full(SLOTS_PER_DAY, np.nan)
    profile[rows["slot"].to_numpy()] = rows["Usage_kWh"].to_numpy(dtype=float)
    return profile


def _fill_from_latest_known(profile: np.ndarray, history: pd.DataFrame) -> np.ndarray:
    """Replace NaN slots with the most recent completed value of the same slot."""
    missing = np.flatnonzero(np.isnan(profile))
    if missing.size == 0:
        return profile

    latest = history.sort_values("timestamp").groupby("slot")["Usage_kWh"].last()
    filled = profile.copy()
    for slot in missing:
        if slot not in latest.index:
            raise ValueError(f"history has no observation of slot {int(slot)}")
        filled[slot] = float(latest.loc[slot])
    return filled


def _lagged_profile(
    history: pd.DataFrame, target_day: pd.Timestamp, lag: pd.Timedelta
) -> np.ndarray:
    source = pd.Timestamp(target_day) - lag
    return _fill_from_latest_known(_day_profile(history, source), history)


def yesterday(history: pd.DataFrame, target_day: pd.Timestamp) -> np.ndarray:
    """Persistence: day D looks like D-1, slot for slot."""
    return _lagged_profile(history, target_day, ONE_DAY)


def last_week(history: pd.DataFrame, target_day: pd.Timestamp) -> np.ndarray:
    """Seasonal persistence: day D looks like D-7, which shares its day type."""
    return _lagged_profile(history, target_day, ONE_WEEK)


def average_profile(
    history: pd.DataFrame,
    target_day: pd.Timestamp,
    *,
    weeks: int = DEFAULT_WEEKS,
) -> np.ndarray:
    """Per-slot mean over every same-day-type day in the last ``weeks`` weeks.

    design.md defines this as "the last 4 weeks", so the window is calendar
    weeks, not the last four days of that type: a Weekday target averages
    roughly 20 weekdays, not 4.
    """
    day = pd.Timestamp(target_day)
    window_start = day - pd.Timedelta(days=7 * weeks)
    known = pd.DatetimeIndex(sorted(history["operational_day"].unique()))
    earlier = known[(known < day) & (known >= window_start)]
    if len(earlier) == 0:
        raise ValueError(f"history has no day in the {weeks} week(s) before {day.date()}")

    target_type = day_type(pd.Series([day])).iloc[0]
    types = day_type(pd.Series(earlier))
    chosen = earlier[(types == target_type).to_numpy()]
    if len(chosen) == 0:
        raise ValueError(
            f"history has no {target_type} in the {weeks} week(s) before source day {day.date()}"
        )
    profiles = [_fill_from_latest_known(_day_profile(history, d), history) for d in chosen]
    return np.asarray(np.vstack(profiles).mean(axis=0), dtype=float)
