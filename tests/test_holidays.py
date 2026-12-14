from pathlib import Path

import pandas as pd

from steel_energy.data.holidays_kr import (
    build_kr_holidays_2018,
    load_holidays,
    write_holidays_csv,
)


def test_new_year_is_holiday() -> None:
    df = build_kr_holidays_2018()
    assert pd.Timestamp("2018-01-01") in set(df["date"])


def test_count_reasonable() -> None:
    df = build_kr_holidays_2018()
    assert 12 <= len(df) <= 25


def test_round_trip(tmp_path: Path) -> None:
    df = build_kr_holidays_2018()
    out = write_holidays_csv(df, tmp_path / "kr.csv")
    back = load_holidays(out)
    assert list(back["date"]) == list(df["date"])
