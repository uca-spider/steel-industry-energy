"""Whole-day summaries of the days before the forecast time.

Everything here describes D-1 or D-7, both of which closed before 23:45 of
D-1, so the kVarh and power-factor columns are legal as aggregates of those
days (CLAUDE.md rule #2 bans them only as same-interval values on day D).

The production thresholds come from the *training split only*. Daily totals
there are sharply bimodal: 34 of 243 days sit below 400 kWh, exactly one lands
in 400-600, and production days run from 600 up. At interval level, 13,536
intervals fall below 10 kWh and only 148 land in 10-15. Re-tuning either
number on validation would be threshold selection on the selection set.
"""

import pandas as pd

from steel_energy.evaluation.backtest import SLOTS_PER_DAY

PRODUCTION_DAY_KWH = 600.0
PRODUCTION_INTERVAL_KWH = 10.0

#: Slots 0-94. Slot 95 of D-1 has not closed at the forecast time, so both
#: lag days use this window and stay comparable with each other.
AGGREGATE_SLOTS = range(0, 95)

ELECTRICAL_COLUMNS = (
    "Lagging_Current_Reactive.Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh",
    "Lagging_Current_Power_Factor",
    "Leading_Current_Power_Factor",
)

_ELECTRICAL_NAMES = (
    "d1_mean_lagging_kvarh",
    "d1_mean_leading_kvarh",
    "d1_mean_lagging_pf",
    "d1_mean_leading_pf",
)

_SUMMARY_KEYS = ("total", "peak", "start_slot", "is_production")

AGGREGATE_COLUMNS = (
    *(f"d1_{key}" for key in _SUMMARY_KEYS),
    *(f"d7_{key}" for key in _SUMMARY_KEYS),
    *_ELECTRICAL_NAMES,
)

LAG_DAYS_FOR_SUMMARY = (1, 7)


def _day_rows(history: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    rows = history[history["operational_day"] == pd.Timestamp(day).normalize()]
    return rows[rows["slot"].isin(AGGREGATE_SLOTS)]


def day_summary(history: pd.DataFrame, day: pd.Timestamp) -> dict[str, float]:
    """Total, peak, production start slot and production flag for ``day``.

    ``start_slot`` is NaN on an idle day: there is no start to report, and a
    sentinel like -1 would be a number the model could average.
    """
    rows = _day_rows(history, day)
    if rows.empty:
        return dict.fromkeys(_SUMMARY_KEYS, float("nan"))

    usage = rows.sort_values("slot")["Usage_kWh"].astype(float)
    total = float(usage.sum())
    producing = rows.sort_values("slot").loc[usage.to_numpy() > PRODUCTION_INTERVAL_KWH, "slot"]

    return {
        "total": total,
        "peak": float(usage.max()),
        "start_slot": float(producing.iloc[0]) if len(producing) else float("nan"),
        "is_production": float(total > PRODUCTION_DAY_KWH),
    }


def _electrical_means(history: pd.DataFrame, day: pd.Timestamp) -> dict[str, float]:
    rows = _day_rows(history, day)
    if rows.empty:
        return dict.fromkeys(_ELECTRICAL_NAMES, float("nan"))
    return {
        name: float(rows[column].astype(float).mean())
        for name, column in zip(_ELECTRICAL_NAMES, ELECTRICAL_COLUMNS, strict=True)
    }


def aggregate_features(history: pd.DataFrame, target_day: pd.Timestamp) -> pd.DataFrame:
    """Day-level summaries of D-1 and D-7, repeated across all 96 slots."""
    day = pd.Timestamp(target_day).normalize()

    values: dict[str, float] = {}
    for lag in LAG_DAYS_FOR_SUMMARY:
        summary = day_summary(history, day - pd.Timedelta(days=lag))
        values.update({f"d{lag}_{key}": summary[key] for key in _SUMMARY_KEYS})
    values.update(_electrical_means(history, day - pd.Timedelta(days=1)))

    frame = pd.DataFrame(values, index=pd.RangeIndex(SLOTS_PER_DAY))
    return frame[list(AGGREGATE_COLUMNS)]
