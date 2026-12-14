"""End-of-interval timestamp correction and operational-day / slot derivation.

The raw file marks each row with the **end** of a 15-minute interval. A row
whose clock time is ``00:00`` is dated the written day but is really ``24:00``
of that day, i.e. ``00:00`` of the next day, so it is shifted by +1 day. The
operational day is ``date(timestamp - 15min)`` and the slot is ``0..95`` from
the start of that interval.
"""

import pandas as pd

RAW_DATE_FORMAT = "%d/%m/%Y %H:%M"
INTERVAL = pd.Timedelta("15min")


def to_end_of_interval(raw_ts: pd.Series) -> pd.Series:
    """Return end-of-interval timestamps, shifting every ``00:00`` row by +1 day."""
    ts = pd.to_datetime(raw_ts)
    is_midnight = (ts.dt.hour == 0) & (ts.dt.minute == 0) & (ts.dt.second == 0)
    return ts.mask(is_midnight, ts + pd.Timedelta(days=1))


def operational_day(ts_end: pd.Series) -> pd.Series:
    """The calendar day an interval belongs to: ``date(ts_end - 15min)``."""
    return (ts_end - INTERVAL).dt.normalize()


def slot_of_day(ts_end: pd.Series) -> pd.Series:
    """Index ``0..95`` of the interval within its operational day."""
    start = ts_end - INTERVAL
    delta = start - start.dt.normalize()
    return (delta // INTERVAL).astype(int)
