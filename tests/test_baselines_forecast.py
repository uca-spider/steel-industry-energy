"""Task-A forecast baselines.

The synthetic history encodes each value as ``day_offset * 100 + slot``, so an
exact array assertion proves which day a baseline actually read.
"""

import numpy as np
import pandas as pd
import pytest

from steel_energy.models.baselines_forecast import (
    average_profile,
    last_week,
    yesterday,
)

SLOTS = 96
START = pd.Timestamp("2018-03-01")  # a Thursday


def _make_history(n_days: int, *, drop_last_slot: bool = True) -> pd.DataFrame:
    """Build ``n_days`` complete operational days starting at ``START``.

    ``drop_last_slot`` mirrors what the backtest harness really hands a model:
    the interval ending at 00:00 of the target day has not completed at the
    23:45 forecast time, so slot 95 of D-1 is absent from history.
    """
    rows = []
    for offset in range(n_days):
        day = START + pd.Timedelta(days=offset)
        for slot in range(SLOTS):
            rows.append(
                {
                    "timestamp": day + pd.Timedelta(minutes=15 * (slot + 1)),
                    "operational_day": day,
                    "slot": slot,
                    "Usage_kWh": float(offset * 100 + slot),
                }
            )
    df = pd.DataFrame(rows)
    if drop_last_slot:
        last_day = START + pd.Timedelta(days=n_days - 1)
        df = df[~((df["operational_day"] == last_day) & (df["slot"] == 95))]
    return df.reset_index(drop=True)


def test_yesterday_returns_previous_day_profile() -> None:
    history = _make_history(3)  # 2018-03-01..03-03, 03-03 missing slot 95
    result = yesterday(history, pd.Timestamp("2018-03-04"))

    expected = np.arange(SLOTS, dtype=float) + 200.0
    # Slot 95 of D-1 has not completed at forecast time; the most recent
    # observation of that slot is D-2's.
    expected[95] = 100.0 + 95.0
    np.testing.assert_allclose(result, expected)


def test_last_week_returns_d_minus_7_profile() -> None:
    history = _make_history(10)  # 2018-03-01..03-10
    result = last_week(history, pd.Timestamp("2018-03-11"))

    np.testing.assert_allclose(result, np.arange(SLOTS, dtype=float) + 300.0)


def test_average_profile_averages_same_day_type_only() -> None:
    history = _make_history(24)  # 2018-03-01..03-24
    result = average_profile(history, pd.Timestamp("2018-03-25"), weeks=4)

    # Sundays before the target are offsets 3, 10 and 17; their mean is 10.
    np.testing.assert_allclose(result, np.arange(SLOTS, dtype=float) + 1000.0)


def test_missing_source_day_raises() -> None:
    history = _make_history(3)  # 2018-03-01..03-03; D-7 of 03-11 is absent

    with pytest.raises(ValueError, match="2018-03-04"):
        last_week(history, pd.Timestamp("2018-03-11"))


def test_average_profile_weekday_target_uses_every_weekday_in_the_window() -> None:
    history = _make_history(24)
    target = pd.Timestamp("2018-03-25") + pd.Timedelta(days=1)  # Monday 03-26

    result = average_profile(history, target, weeks=1)

    # Weekdays in 03-19..03-25 are offsets 18,19,20,21,22 (Mon-Fri); mean 20.
    np.testing.assert_allclose(result, np.arange(SLOTS, dtype=float) + 2000.0)
