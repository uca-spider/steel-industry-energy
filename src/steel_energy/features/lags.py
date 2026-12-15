"""Same-slot lag features: what this slot drew on earlier days.

``Usage_kWh`` is the target, so it may only ever appear as a lag strictly
before the forecast time (CLAUDE.md rule #2). A slot with no source
observation becomes NaN rather than an error: the first fortnight of training
has no D-14, and slot 95 of D-1 has not closed at 23:45, so missing values are
a normal operating condition here, not a fault.
"""

import numpy as np
import pandas as pd

from steel_energy.evaluation.backtest import SLOTS_PER_DAY

LAG_DAYS = (1, 2, 7, 14)
LAG_COLUMNS = tuple(f"usage_lag_{days}d" for days in LAG_DAYS)


def lag_features(history: pd.DataFrame, target_day: pd.Timestamp) -> pd.DataFrame:
    """Value of the same slot on each day in :data:`LAG_DAYS` before ``target_day``."""
    day = pd.Timestamp(target_day).normalize()
    slots = pd.RangeIndex(SLOTS_PER_DAY)

    columns: dict[str, pd.Series] = {}
    for days, name in zip(LAG_DAYS, LAG_COLUMNS, strict=True):
        source = history[history["operational_day"] == day - pd.Timedelta(days=days)]
        if source.empty:
            columns[name] = pd.Series(np.nan, index=slots, dtype=float)
            continue
        by_slot = source.set_index("slot")["Usage_kWh"].astype(float)
        columns[name] = by_slot.reindex(slots)

    return pd.DataFrame(columns, index=slots)[list(LAG_COLUMNS)]
