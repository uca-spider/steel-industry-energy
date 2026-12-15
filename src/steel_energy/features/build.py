"""The feature builder. There is exactly one, and both training and serving
call it (CLAUDE.md rule #6).

That is not a convention here but a structure: :func:`build_training_matrix`
produces its rows by slicing history at the forecast time and calling
:func:`build_day_features`, the same function the serving path calls. A
feature cannot therefore exist in training and be missing at serving, or be
computed differently in the two, because there is only one computation.

``build_day_features`` cuts ``history`` at the forecast time itself, even
though the backtest harness already cut it. The cut is idempotent, so the
second one costs nothing -- and it means the guarantee holds for *any* caller,
not only for callers that remembered. M2's review found the harness enforcing
the time dimension while leaving the column dimension to convention; this is
the same lesson applied to the builder.
"""

import pandas as pd

from steel_energy.evaluation.backtest import forecast_time
from steel_energy.features.aggregates import AGGREGATE_COLUMNS, aggregate_features
from steel_energy.features.calendar import CALENDAR_COLUMNS, calendar_features
from steel_energy.features.lags import LAG_COLUMNS, lag_features

FEATURE_COLUMNS = CALENDAR_COLUMNS + LAG_COLUMNS + AGGREGATE_COLUMNS

TARGET_COLUMN = "Usage_kWh"
INDEX_NAMES = ["operational_day", "slot"]


def build_day_features(
    history: pd.DataFrame,
    target_day: pd.Timestamp,
    *,
    holidays: set[pd.Timestamp],
    schedule_table: pd.DataFrame,
) -> pd.DataFrame:
    """The 96-row feature frame for ``target_day``, in fixed column order.

    ``history`` is cut at 23:45 of D-1 here regardless of what the caller
    passed, so no feature can read the target day or the interval that is
    still running at the forecast time.
    """
    day = pd.Timestamp(target_day).normalize()
    visible = history[history["timestamp"] <= forecast_time(day)]
    parts = [
        calendar_features(day, holidays=holidays, schedule_table=schedule_table),
        lag_features(visible, day),
        aggregate_features(visible, day),
    ]
    features = pd.concat(parts, axis=1)
    return features[list(FEATURE_COLUMNS)]


def build_training_matrix(
    df: pd.DataFrame,
    days: pd.DatetimeIndex,
    *,
    holidays: set[pd.Timestamp],
    schedule_table: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Features and target for every slot of every day in ``days``.

    Each day's history is cut at its own forecast time, so a training row
    never contains anything the serving path would not have had.
    """
    feature_frames: list[pd.DataFrame] = []
    targets: list[pd.Series] = []

    for target_day in days:
        day = pd.Timestamp(target_day).normalize()
        history = df[df["timestamp"] <= forecast_time(day)]
        features = build_day_features(
            history, day, holidays=holidays, schedule_table=schedule_table
        )
        features.index = pd.MultiIndex.from_product([[day], features.index], names=INDEX_NAMES)
        feature_frames.append(features)

        actual = df[df["operational_day"] == day].sort_values("slot")
        targets.append(pd.Series(actual[TARGET_COLUMN].to_numpy(dtype=float), index=features.index))

    X = pd.concat(feature_frames)
    y = pd.concat(targets)
    y.name = TARGET_COLUMN
    return X, y
