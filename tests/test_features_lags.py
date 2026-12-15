"""Same-slot lag features.

The synthetic history encodes ``Usage_kWh = day_offset * 100 + slot``, so an
exact value says which day a lag actually read.
"""

import pandas as pd

from steel_energy.features.lags import LAG_COLUMNS, LAG_DAYS, lag_features

SLOTS = 96
START = pd.Timestamp("2018-03-01")


def _history(n_days: int, *, cut_last_slot: bool = True) -> pd.DataFrame:
    """``n_days`` days from START; the final day loses slot 95 by default.

    That cut is what the backtest really hands a model: the interval ending at
    00:00 of the target day has not closed at the 23:45 forecast time.
    """
    rows = [
        {
            "timestamp": START + pd.Timedelta(days=offset, minutes=15 * (slot + 1)),
            "operational_day": START + pd.Timedelta(days=offset),
            "slot": slot,
            "Usage_kWh": float(offset * 100 + slot),
        }
        for offset in range(n_days)
        for slot in range(SLOTS)
    ]
    df = pd.DataFrame(rows)
    if cut_last_slot:
        last = START + pd.Timedelta(days=n_days - 1)
        df = df[~((df["operational_day"] == last) & (df["slot"] == 95))]
    return df.reset_index(drop=True)


def test_each_lag_reads_its_own_day() -> None:
    history = _history(15)  # offsets 0..14, i.e. 2018-03-01..03-15
    target = START + pd.Timedelta(days=15)  # 2018-03-16

    result = lag_features(history, target)

    assert list(result.columns) == list(LAG_COLUMNS)
    assert result.loc[30, "usage_lag_1d"] == 14 * 100 + 30
    assert result.loc[30, "usage_lag_2d"] == 13 * 100 + 30
    assert result.loc[30, "usage_lag_7d"] == 8 * 100 + 30
    assert result.loc[30, "usage_lag_14d"] == 1 * 100 + 30


def test_slot_95_of_d_minus_1_is_nan() -> None:
    history = _history(15)
    target = START + pd.Timedelta(days=15)

    result = lag_features(history, target)

    assert result["usage_lag_1d"].isna().loc[95]
    assert result.loc[94, "usage_lag_1d"] == 14 * 100 + 94
    # Older source days closed long before the forecast time, so their slot 95
    # is genuinely available.
    assert result.loc[95, "usage_lag_7d"] == 8 * 100 + 95
    assert result.loc[95, "usage_lag_14d"] == 1 * 100 + 95


def test_missing_source_day_gives_nan_not_an_exception() -> None:
    history = _history(3)  # only 2018-03-01..03-03
    target = START + pd.Timedelta(days=3)

    result = lag_features(history, target)

    assert len(result) == SLOTS
    assert result["usage_lag_14d"].isna().all()
    assert result["usage_lag_7d"].isna().all()
    assert result["usage_lag_1d"].notna().sum() == SLOTS - 1


def test_lag_days_match_the_column_names() -> None:
    assert LAG_DAYS == (1, 2, 7, 14)
    assert tuple(f"usage_lag_{days}d" for days in LAG_DAYS) == LAG_COLUMNS
