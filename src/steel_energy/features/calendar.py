"""Day-D calendar features for the forecast task.

These are the only features that describe day D itself. They are legal under
the anti-leakage rule because a calendar is known in advance: the date, the
tariff season, the public-holiday list and the rule-derived tariff period all
exist before the 23:45 forecast time on D-1. The actual ``Load_Type`` of day D
is *not* here, and must never be (CLAUDE.md rule #2).
"""

import pandas as pd

from steel_energy.evaluation.backtest import SLOTS_PER_DAY
from steel_energy.models.schedule import apply_schedule_table, is_winter

CALENDAR_COLUMNS = (
    "slot",
    "day_of_week",
    "is_weekend",
    "is_holiday",
    "is_winter",
    "tariff_period",
)

WEEKEND_DAYS = (5, 6)  # Saturday, Sunday


def calendar_features(
    target_day: pd.Timestamp,
    *,
    holidays: set[pd.Timestamp],
    schedule_table: pd.DataFrame,
) -> pd.DataFrame:
    """Calendar facts for every slot of ``target_day``.

    Takes no history: if this function ever needed measurement data, that
    would itself be a leak.
    """
    day = pd.Timestamp(target_day).normalize()
    slots = pd.RangeIndex(SLOTS_PER_DAY)
    keyed = pd.DataFrame({"operational_day": day, "slot": slots}, index=slots)

    is_holiday = day in holidays
    features = pd.DataFrame(
        {
            "slot": slots,
            "day_of_week": day.day_of_week,
            "is_weekend": day.day_of_week in WEEKEND_DAYS,
            "is_holiday": is_holiday,
            "is_winter": bool(is_winter(pd.Series([day])).iloc[0]),
            "tariff_period": apply_schedule_table(
                keyed,
                schedule_table,
                holidays={day} if is_holiday else None,
            ),
        },
        index=slots,
    )
    return features[list(CALENDAR_COLUMNS)]
