"""Pandera schema and dataset-level checks for the processed frame."""

from typing import cast

import pandas as pd
import pandera.pandas as pa

LOAD_TYPES = ("Light_Load", "Medium_Load", "Maximum_Load")
WEEK_STATUS = ("Weekday", "Weekend")
INTERVAL = pd.Timedelta("15min")
COVERAGE_START = pd.Timestamp("2018-01-01 00:15")
COVERAGE_END = pd.Timestamp("2019-01-01 00:00")


def _nsm_matches_timestamp(df: pd.DataFrame) -> "pd.Series[bool]":
    expected = df["timestamp"].dt.hour * 3600 + df["timestamp"].dt.minute * 60
    return cast("pd.Series[bool]", df["NSM"] == expected)


def _day_of_week_matches(df: pd.DataFrame) -> "pd.Series[bool]":
    return cast("pd.Series[bool]", df["Day_of_week"] == df["operational_day"].dt.day_name())


def _week_status_matches(df: pd.DataFrame) -> "pd.Series[bool]":
    expected = (
        df["Day_of_week"].isin(["Saturday", "Sunday"]).map({True: "Weekend", False: "Weekday"})
    )
    return df["WeekStatus"] == expected


raw_schema = pa.DataFrameSchema(
    columns={
        "timestamp": pa.Column("datetime64[ns]"),
        "operational_day": pa.Column("datetime64[ns]"),
        "slot": pa.Column(int, pa.Check.in_range(0, 95)),
        "Usage_kWh": pa.Column(float, pa.Check.ge(0)),
        "Lagging_Current_Reactive.Power_kVarh": pa.Column(float, pa.Check.ge(0)),
        "Leading_Current_Reactive_Power_kVarh": pa.Column(float, pa.Check.ge(0)),
        "CO2(tCO2)": pa.Column(float, pa.Check.ge(0)),
        "Lagging_Current_Power_Factor": pa.Column(float, pa.Check.in_range(0, 100)),
        "Leading_Current_Power_Factor": pa.Column(float, pa.Check.in_range(0, 100)),
        "NSM": pa.Column(int),
        "WeekStatus": pa.Column(str, pa.Check.isin(WEEK_STATUS)),
        "Day_of_week": pa.Column(str),
        "Load_Type": pa.Column(str, pa.Check.isin(LOAD_TYPES)),
    },
    checks=[
        pa.Check(_nsm_matches_timestamp, error="NSM inconsistent with timestamp clock time"),
        pa.Check(_day_of_week_matches, error="Day_of_week inconsistent with operational_day"),
        pa.Check(_week_status_matches, error="WeekStatus inconsistent with Day_of_week"),
    ],
    strict=False,
    coerce=False,
)


def validate_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Validate the processed frame against :data:`raw_schema` (collects all errors)."""
    return raw_schema.validate(df, lazy=True)


def check_dataset_level(df: pd.DataFrame, expected_rows: int | None) -> None:
    """Check timestamp monotonicity, uniqueness and 15-minute gaplessness.

    When ``expected_rows`` is given, also check the exact row count and that
    coverage runs from 2018-01-01 00:15 to 2019-01-01 00:00.
    """
    ts = df["timestamp"]
    if not ts.is_monotonic_increasing:
        raise ValueError("timestamps are not monotonically increasing")
    if not ts.is_unique:
        raise ValueError("timestamps are not unique")
    diffs = ts.diff().dropna()
    if not bool((diffs == INTERVAL).all()):
        raise ValueError("timestamps are not gap-free at a 15-minute cadence")
    if expected_rows is not None:
        if len(df) != expected_rows:
            raise ValueError(f"expected {expected_rows} rows, got {len(df)}")
        if ts.iloc[0] != COVERAGE_START or ts.iloc[-1] != COVERAGE_END:
            raise ValueError(
                f"coverage must be {COVERAGE_START}..{COVERAGE_END}, "
                f"got {ts.iloc[0]}..{ts.iloc[-1]}"
            )
