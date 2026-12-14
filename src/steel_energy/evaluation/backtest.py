"""Rolling-origin backtest: one forecast origin per operational day.

The harness is where anti-leakage is enforced structurally (CLAUDE.md rule #2):
a ``PredictFn`` only ever receives history whose timestamps are at or before
23:45 of D-1, so a model physically cannot see the day it is predicting. Note
that the interval *ending* at 00:00 of day D (slot 95 of D-1) has not completed
at the forecast time and is therefore excluded as well.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

SLOTS_PER_DAY = 96
FORECAST_CUTOFF = pd.Timedelta("15min")

#: Columns a forecast model may never see (CLAUDE.md rule #2). ``CO2(tCO2)`` is
#: ``Usage_kWh`` times an emission factor -- the target in disguise -- and the
#: actual ``Load_Type`` is banned as a forecast feature; only the rule-derived
#: tariff period may stand in for it.
BANNED_FORECAST_COLUMNS = ("CO2(tCO2)", "Load_Type")

PredictFn = Callable[[pd.DataFrame, pd.Timestamp], np.ndarray]


def forecast_time(target_day: pd.Timestamp) -> pd.Timestamp:
    """The moment the forecast for ``target_day`` is made: 23:45 of D-1."""
    return pd.Timestamp(target_day) - FORECAST_CUTOFF


def rolling_origin_forecast(
    df: pd.DataFrame,
    days: pd.DatetimeIndex,
    predict_fn: PredictFn,
) -> pd.DataFrame:
    """Run ``predict_fn`` once per day in ``days`` and collect predictions.

    Returns one row per (day, slot) with ``operational_day``, ``slot``,
    ``y_true`` and ``y_pred``.
    """
    visible = df.drop(columns=list(BANNED_FORECAST_COLUMNS), errors="ignore")

    frames: list[pd.DataFrame] = []
    for target_day in days:
        day = pd.Timestamp(target_day)
        history = visible[visible["timestamp"] <= forecast_time(day)]
        predictions = np.asarray(predict_fn(history, day), dtype=float)
        if predictions.shape != (SLOTS_PER_DAY,):
            raise ValueError(
                f"predict_fn must return {SLOTS_PER_DAY} values for {day.date()}, "
                f"got shape {predictions.shape}"
            )

        actual = df[df["operational_day"] == day].sort_values("slot")
        if actual["slot"].tolist() != list(range(SLOTS_PER_DAY)):
            raise ValueError(
                f"actual rows for {day.date()} must be slots 0-{SLOTS_PER_DAY - 1} exactly, "
                f"got {len(actual)} rows with {actual['slot'].nunique()} distinct slots"
            )

        frames.append(
            pd.DataFrame(
                {
                    "operational_day": day,
                    "slot": actual["slot"].to_numpy(),
                    "y_true": actual["Usage_kWh"].to_numpy(dtype=float),
                    "y_pred": predictions,
                }
            )
        )

    return pd.concat(frames, ignore_index=True)
