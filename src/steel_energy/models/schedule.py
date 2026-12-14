"""Tariff-period schedule table, derived from training data only.

`Load_Type` is largely a time-of-use tariff schedule, so the modal label per
(tariff season x day type x slot) is both the honest baseline for Task B and a
legal calendar feature for Task A. The table is built from the training split
alone so it never carries information from validation or test.
"""

from pathlib import Path
from typing import cast

import pandas as pd

WINTER_MONTHS = (11, 12, 1, 2)
DEFAULT_LOAD_TYPE = "Light_Load"
KEY_COLUMNS = ["winter", "day_type", "slot"]


def is_winter(operational_day: pd.Series) -> "pd.Series[bool]":
    """True for the winter tariff season (November-February)."""
    return cast("pd.Series[bool]", operational_day.dt.month.isin(WINTER_MONTHS))


def day_type(
    operational_day: pd.Series,
    *,
    holidays: set[pd.Timestamp] | None = None,
) -> pd.Series:
    """Classify days as ``Sunday``, ``Saturday`` or ``Weekday``.

    When ``holidays`` is given, a holiday is treated as a Sunday, which is how
    the plant's load actually behaves on public holidays.
    """
    names = operational_day.dt.day_name()
    result = pd.Series("Weekday", index=operational_day.index, dtype="object")
    result[names == "Saturday"] = "Saturday"
    result[names == "Sunday"] = "Sunday"
    if holidays:
        result[operational_day.dt.normalize().isin(holidays)] = "Sunday"
    return result


def _key_frame(df: pd.DataFrame, holidays: set[pd.Timestamp] | None) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "winter": is_winter(df["operational_day"]).to_numpy(),
            "day_type": day_type(df["operational_day"], holidays=holidays).to_numpy(),
            "slot": df["slot"].to_numpy(),
        },
        index=df.index,
    )


def _modal_label(labels: pd.Series) -> str:
    """Most frequent label in ``labels``; ties go to the first one seen."""
    return str(labels.value_counts().idxmax())


def build_schedule_table(
    train_df: pd.DataFrame,
    *,
    holidays: set[pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """Modal ``Load_Type`` per (winter, day_type, slot), from training rows."""
    keyed = _key_frame(train_df, holidays)
    keyed["Load_Type"] = train_df["Load_Type"].to_numpy()
    modes = keyed.groupby(KEY_COLUMNS, observed=True)["Load_Type"].agg(_modal_label).reset_index()
    return modes.sort_values(KEY_COLUMNS).reset_index(drop=True)


def write_schedule_table(table: pd.DataFrame, path: Path) -> Path:
    """Write the schedule table to ``path`` as CSV and return the path."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return Path(path)


def load_schedule_table(path: Path) -> pd.DataFrame:
    """Read a schedule table back, restoring the boolean ``winter`` column."""
    table = pd.read_csv(path)
    table["winter"] = table["winter"].astype(bool)
    return table


def apply_schedule_table(
    df: pd.DataFrame,
    table: pd.DataFrame,
    *,
    holidays: set[pd.Timestamp] | None = None,
    fallback: str = DEFAULT_LOAD_TYPE,
) -> pd.Series:
    """Predict ``Load_Type`` by looking each row's key up in ``table``.

    A key the training data never produced falls back to ``fallback`` rather
    than raising or yielding NaN, so scoring never breaks on an unseen key.
    """
    keyed = _key_frame(df, holidays)
    merged = keyed.merge(table, on=KEY_COLUMNS, how="left")
    predicted = merged["Load_Type"].fillna(fallback)
    predicted.index = df.index
    return predicted
