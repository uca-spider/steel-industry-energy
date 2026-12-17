"""The one Task B feature builder, in two variants.

Task B's column contract is deliberately *not* Task A's. The `Load_Type` label
is measured at the same interval as the electrical readings, so for B1 those
readings are legitimate inputs to classifying that interval -- it is a nowcast,
not a forecast. B2 is the day-ahead variant and may read only what a calendar
knows in advance, which makes it useful for tariff planning.

`CO2(tCO2)` is banned in both (CLAUDE.md rule 2): it is `Usage_kWh` times an
emission factor, so it would hand B1 the answer.

Because the two variants answer different questions, their scores are not
comparable with each other; the report labels which is which.
"""

from typing import Literal, get_args

import pandas as pd

from steel_energy.features.calendar import CALENDAR_COLUMNS, calendar_features

Variant = Literal["B1", "B2"]

#: Calendar facts plus seconds-from-midnight, which the frame already carries.
CLASSIFY_CALENDAR_COLUMNS: tuple[str, ...] = (*CALENDAR_COLUMNS, "nsm")

#: Same-interval measurements. Legal for B1 only.
CLASSIFY_ELECTRICAL_COLUMNS: tuple[str, ...] = (
    "Usage_kWh",
    "Lagging_Current_Reactive.Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh",
    "Lagging_Current_Power_Factor",
    "Leading_Current_Power_Factor",
)

#: Banned for both variants.
BANNED_FOR_CLASSIFY: tuple[str, ...] = ("CO2(tCO2)",)

TARGET_COLUMN = "Load_Type"


def _calendar_block(
    df: pd.DataFrame,
    *,
    holidays: set[pd.Timestamp],
    schedule_table: pd.DataFrame,
) -> pd.DataFrame:
    """Calendar features per operational day, broadcast back onto every row.

    Built once per day and joined, rather than per row, because the calendar is
    constant within a day and `calendar_features` is the shared implementation.
    """
    days = pd.DatetimeIndex(sorted(df["operational_day"].unique()))
    per_day = []
    for day in days:
        block = calendar_features(day, holidays=holidays, schedule_table=schedule_table)
        block = block.assign(operational_day=day)
        per_day.append(block)

    table = pd.concat(per_day, ignore_index=True)
    keys = df[["operational_day", "slot"]].reset_index(drop=True)
    joined = keys.merge(table, on=["operational_day", "slot"], how="left")
    joined.index = df.index
    return joined[list(CALENDAR_COLUMNS)]


def build_classify_matrix(
    df: pd.DataFrame,
    *,
    holidays: set[pd.Timestamp],
    schedule_table: pd.DataFrame,
    variant: Variant,
) -> tuple[pd.DataFrame, pd.Series]:
    """Features and target for ``variant``, one row in and one row out.

    Raises on an unknown variant rather than silently defaulting, because a
    typo that quietly produced B1 columns for a B2 run would publish a nowcast
    as a day-ahead number.
    """
    if variant not in get_args(Variant):
        raise ValueError(f"unknown variant {variant!r}; expected one of {get_args(Variant)}")

    features = _calendar_block(df, holidays=holidays, schedule_table=schedule_table)
    features["nsm"] = df["NSM"].to_numpy()

    if variant == "B1":
        for column in CLASSIFY_ELECTRICAL_COLUMNS:
            features[column] = df[column].to_numpy()
        ordered = [*CLASSIFY_CALENDAR_COLUMNS, *CLASSIFY_ELECTRICAL_COLUMNS]
    else:
        ordered = list(CLASSIFY_CALENDAR_COLUMNS)

    return features[ordered], df[TARGET_COLUMN]
