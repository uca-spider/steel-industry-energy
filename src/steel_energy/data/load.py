"""Read the raw CSV, correct timestamps, derive fields, validate, write Parquet."""

from pathlib import Path

import pandas as pd

from steel_energy.data.schema import check_dataset_level, validate_frame
from steel_energy.data.timestamps import (
    RAW_DATE_FORMAT,
    operational_day,
    slot_of_day,
    to_end_of_interval,
)


def read_raw_csv(path: Path) -> pd.DataFrame:
    """Read the raw CSV (BOM-aware), parsing ``date`` with the raw format."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["date"] = pd.to_datetime(df["date"], format=RAW_DATE_FORMAT)
    return df


def build_processed(raw_df: pd.DataFrame, expected_rows: int | None = None) -> pd.DataFrame:
    """Correct timestamps, derive operational day/slot, sort, and validate."""
    df = raw_df.copy()
    df["timestamp"] = to_end_of_interval(df["date"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["operational_day"] = operational_day(df["timestamp"])
    df["slot"] = slot_of_day(df["timestamp"])
    validate_frame(df)
    check_dataset_level(df, expected_rows)
    return df


def write_processed_parquet(df: pd.DataFrame, path: Path) -> Path:
    """Write the processed frame to ``path`` as Parquet and return the path."""
    df.to_parquet(path)
    return Path(path)
