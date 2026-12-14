import pandas as pd

from steel_energy.data.timestamps import (
    operational_day,
    slot_of_day,
    to_end_of_interval,
)


def test_midnight_row_shifts_plus_one_day() -> None:
    raw = pd.Series(pd.to_datetime(["2018-01-01 23:45", "2018-01-01 00:00", "2018-01-02 00:15"]))
    out = to_end_of_interval(raw)
    expected = pd.Series(
        pd.to_datetime(["2018-01-01 23:45", "2018-01-02 00:00", "2018-01-02 00:15"])
    )
    pd.testing.assert_series_equal(out, expected)


def test_year_boundary_midnight() -> None:
    raw = pd.Series(pd.to_datetime(["2018-12-31 00:00"]))
    out = to_end_of_interval(raw)
    assert out.iloc[0] == pd.Timestamp("2019-01-01 00:00")


def test_operational_day_and_slot() -> None:
    ts_end = pd.Series(pd.to_datetime(["2018-01-01 00:15", "2018-01-01 23:45", "2018-01-02 00:00"]))
    days = operational_day(ts_end)
    slots = slot_of_day(ts_end)
    assert list(days) == [
        pd.Timestamp("2018-01-01"),
        pd.Timestamp("2018-01-01"),
        pd.Timestamp("2018-01-01"),
    ]
    assert list(slots) == [0, 94, 95]


def test_non_midnight_unchanged() -> None:
    raw = pd.Series(pd.to_datetime(["2018-03-05 13:30"]))
    out = to_end_of_interval(raw)
    assert out.iloc[0] == pd.Timestamp("2018-03-05 13:30")
