"""Task-B classification baselines.

`Load_Type` is mostly a tariff schedule, so the honest bar is not the majority
class but the schedule rule itself: a model only earns its keep by getting the
*deviating days* right, which `deviating_day_mask` isolates.
"""

import pandas as pd

from steel_energy.models.schedule import (
    DEFAULT_LOAD_TYPE,
    apply_schedule_table,
)


def majority_class(df: pd.DataFrame) -> pd.Series:
    """Predict the training majority label for every row."""
    return pd.Series(DEFAULT_LOAD_TYPE, index=df.index, dtype="object")


def schedule_rule(df: pd.DataFrame, table: pd.DataFrame) -> pd.Series:
    """Predict from the tariff-period schedule table, calendar only."""
    return apply_schedule_table(df, table)


def schedule_rule_with_holidays(
    df: pd.DataFrame,
    table: pd.DataFrame,
    holidays: set[pd.Timestamp],
) -> pd.Series:
    """Schedule rule, with public holidays treated as Sundays."""
    return apply_schedule_table(df, table, holidays=holidays)


def deviating_day_mask(df: pd.DataFrame, y_pred: pd.Series) -> "pd.Series[bool]":
    """True for every row of a day on which ``y_pred`` is wrong at least once.

    Scoring on these rows alone answers the question that matters: can a model
    beat the calendar on the days the calendar gets wrong?
    """
    wrong = y_pred.to_numpy() != df["Load_Type"].to_numpy()
    per_day = pd.Series(wrong, index=df.index).groupby(df["operational_day"]).transform("any")
    return per_day.astype(bool)
