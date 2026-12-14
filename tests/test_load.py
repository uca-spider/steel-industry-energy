from pathlib import Path

import pandas as pd

from steel_energy.data.load import build_processed, read_raw_csv, write_processed_parquet

FIXTURE = Path(__file__).parent / "fixtures" / "mini_steel.csv"


def test_read_raw_csv_strips_bom() -> None:
    df = read_raw_csv(FIXTURE)
    assert "date" in df.columns
    assert "﻿date" not in df.columns
    assert len(df) == 192


def test_build_processed_orders_and_derives() -> None:
    raw = read_raw_csv(FIXTURE)
    df = build_processed(raw, expected_rows=None)

    assert df["timestamp"].is_monotonic_increasing
    assert df["operational_day"].iloc[0] == pd.Timestamp("2018-01-01")
    assert df["slot"].iloc[0] == 0

    jan2_midnight = df[df["timestamp"] == pd.Timestamp("2018-01-02 00:00")]
    assert len(jan2_midnight) == 1
    assert jan2_midnight["slot"].iloc[0] == 95
    assert jan2_midnight["operational_day"].iloc[0] == pd.Timestamp("2018-01-01")


def test_build_processed_round_trip_parquet(tmp_path: Path) -> None:
    raw = read_raw_csv(FIXTURE)
    df = build_processed(raw, expected_rows=None)
    out = write_processed_parquet(df, tmp_path / "processed.parquet")
    back = pd.read_parquet(out)
    pd.testing.assert_frame_equal(back, df)
