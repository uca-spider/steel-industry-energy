"""Slices of forecast error, so a headline MAE can be explained.

design.md requires this analysis for every forecast model: where the error sits
matters more than its average. A model that is excellent on working days and
hopeless on shutdowns needs a different fix from one that is uniformly vague.

Every function takes the scored frame produced by
:func:`steel_energy.evaluation.backtest.rolling_origin_forecast`:
``operational_day``, ``slot``, ``y_true``, ``y_pred``.
"""

import json
from collections.abc import Hashable
from pathlib import Path
from typing import Any

import pandas as pd

from steel_energy.features.aggregates import PRODUCTION_DAY_KWH
from steel_energy.models.schedule import day_type

SLOTS_PER_HOUR = 4


def _with_error(scored: pd.DataFrame) -> pd.DataFrame:
    frame = scored.copy()
    frame["error"] = frame["y_pred"] - frame["y_true"]
    frame["absolute_error"] = frame["error"].abs()
    return frame


def _aggregate(frame: pd.DataFrame, key: str) -> pd.DataFrame:
    grouped = frame.groupby(key, observed=True).agg(
        mae=("absolute_error", "mean"),
        bias=("error", "mean"),
        n=("absolute_error", "size"),
    )
    return grouped.reset_index()


def error_by_hour(scored: pd.DataFrame) -> pd.DataFrame:
    """MAE and bias per hour of the day, averaged over the hour's four slots."""
    frame = _with_error(scored)
    frame["hour"] = frame["slot"] // SLOTS_PER_HOUR
    return _aggregate(frame, "hour").sort_values("hour", ignore_index=True)


def error_by_weekday(scored: pd.DataFrame) -> pd.DataFrame:
    """MAE and bias per day name."""
    frame = _with_error(scored)
    frame["day_of_week"] = frame["operational_day"].dt.day_name()
    return _aggregate(frame, "day_of_week").sort_values("mae", ascending=False, ignore_index=True)


def error_by_day_class(scored: pd.DataFrame, *, holidays: set[pd.Timestamp]) -> pd.DataFrame:
    """MAE and bias for holidays against ordinary working days."""
    frame = _with_error(scored)
    is_holiday = frame["operational_day"].dt.normalize().isin(holidays)
    frame["day_class"] = is_holiday.map({True: "holiday", False: "working_day"})
    return _aggregate(frame, "day_class").sort_values("day_class", ignore_index=True)


def worst_days(
    scored: pd.DataFrame,
    n: int = 10,
    *,
    holidays: set[pd.Timestamp],
) -> pd.DataFrame:
    """The ``n`` days with the largest absolute error on the daily total.

    Each row carries enough context to explain the miss rather than merely
    report it: whether the day was a holiday, its schedule class, and whether
    the plant was actually producing.
    """
    frame = _with_error(scored)
    per_day = frame.groupby("operational_day", observed=True).agg(
        daily_total_error=("error", "sum"),
        mae=("absolute_error", "mean"),
        actual_total=("y_true", "sum"),
        predicted_total=("y_pred", "sum"),
    )
    per_day["daily_total_error"] = per_day["daily_total_error"].abs()
    per_day = per_day.reset_index()

    per_day["is_holiday"] = per_day["operational_day"].dt.normalize().isin(holidays)
    per_day["day_type"] = day_type(per_day["operational_day"], holidays=holidays)
    per_day["was_production_day"] = per_day["actual_total"] > PRODUCTION_DAY_KWH

    ordered = per_day.sort_values("daily_total_error", ascending=False, ignore_index=True)
    return ordered.head(n)


def error_analysis_report(
    scored: pd.DataFrame,
    *,
    holidays: set[pd.Timestamp],
    n_worst: int = 10,
) -> dict[str, list[dict[Hashable, Any]]]:
    """All four mandatory breakdowns as JSON-ready records."""
    return {
        "by_hour": error_by_hour(scored).to_dict(orient="records"),
        "by_weekday": error_by_weekday(scored).to_dict(orient="records"),
        "by_day_class": error_by_day_class(scored, holidays=holidays).to_dict(orient="records"),
        "worst_days": worst_days(scored, n_worst, holidays=holidays)
        .assign(operational_day=lambda frame: frame["operational_day"].dt.strftime("%Y-%m-%d"))
        .to_dict(orient="records"),
    }


def write_error_analysis(
    scored: pd.DataFrame,
    path: Path,
    *,
    holidays: set[pd.Timestamp],
    n_worst: int = 10,
) -> Path:
    """Freeze the breakdowns next to the ladder report and return the path.

    A number published in the README has to be regenerable by a command, or it
    goes stale the next time the model is retrained.
    """
    report = error_analysis_report(scored, holidays=holidays, n_worst=n_worst)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    return destination


DEVIATING_DAY_COLUMNS: tuple[str, ...] = (
    "operational_day",
    "day_type",
    "is_holiday",
    "n_wrong",
    "accuracy",
    "dominant_true",
    "dominant_pred",
)


def _mode(values: pd.Series) -> Any:
    """The most common label, with ties broken by sort order for reproducibility."""
    return values.mode().iat[0]


def classify_confusions(
    y_true: pd.Series,
    y_pred: pd.Series,
    *,
    operational_day: pd.Series,
    mask: "pd.Series[bool]",
) -> pd.DataFrame:
    """Count every (true, predicted) pair on the masked rows, most frequent first.

    ``operational_day`` is carried so the caller can pass the same frame it used
    to build the mask; it is not aggregated over here.
    """
    selected = pd.DataFrame(
        {
            "y_true": pd.Series(y_true).to_numpy(),
            "y_pred": pd.Series(y_pred).to_numpy(),
            "operational_day": pd.Series(operational_day).to_numpy(),
        }
    ).loc[pd.Series(mask).to_numpy()]
    counts = (
        selected.groupby(["y_true", "y_pred"], observed=True)
        .size()
        .reset_index(name="n")
        .sort_values("n", ascending=False, kind="stable")
        .reset_index(drop=True)
    )
    return counts


def deviating_day_table(
    df: pd.DataFrame,
    y_pred: pd.Series,
    *,
    mask: "pd.Series[bool]",
    holidays: set[pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """One row per deviating day, with enough context to explain the failure.

    Without ``holidays`` the ``is_holiday`` column is all ``False``: the caller
    owns the calendar, and guessing one here would quietly mislabel the days
    that matter most.
    """
    frame = pd.DataFrame(
        {
            "operational_day": df["operational_day"].to_numpy(),
            "y_true": df["Load_Type"].to_numpy(),
            "y_pred": pd.Series(y_pred).to_numpy(),
        }
    ).loc[pd.Series(mask).to_numpy()]
    if frame.empty:
        return pd.DataFrame({column: pd.Series(dtype="object") for column in DEVIATING_DAY_COLUMNS})

    frame["correct"] = frame["y_true"] == frame["y_pred"]
    grouped = frame.groupby("operational_day", observed=True)
    table = pd.DataFrame(
        {
            "n_wrong": grouped["correct"].apply(lambda values: int((~values).sum())),
            "accuracy": grouped["correct"].mean(),
            "dominant_true": grouped["y_true"].apply(_mode),
            "dominant_pred": grouped["y_pred"].apply(_mode),
        }
    ).reset_index()
    days = table["operational_day"]
    table["day_type"] = day_type(days, holidays=holidays).to_numpy()
    table["is_holiday"] = days.dt.normalize().isin(holidays or set()).to_numpy()
    return table.loc[:, list(DEVIATING_DAY_COLUMNS)].sort_values(
        "n_wrong", ascending=False, kind="stable"
    )
