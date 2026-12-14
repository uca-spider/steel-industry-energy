"""Korea 2018 public-holiday calendar, stored as a fixed versioned file.

design.md keeps the holiday calendar as a committed file in ``data/external/``
so training and serving see the same calendar regardless of the installed
``holidays`` version.
"""

from pathlib import Path

import holidays
import pandas as pd


def build_kr_holidays_2018() -> pd.DataFrame:
    """Return South-Korea 2018 public holidays as columns ``date`` and ``name``."""
    kr = holidays.country_holidays("KR", years=2018)
    items = sorted(kr.items())
    return pd.DataFrame(
        {
            "date": [pd.Timestamp(day) for day, _ in items],
            "name": [name for _, name in items],
        }
    )


def write_holidays_csv(df: pd.DataFrame, path: Path) -> Path:
    """Write the holiday calendar to ``path`` as CSV and return the path."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return Path(path)


def load_holidays(path: Path) -> pd.DataFrame:
    """Read a holiday-calendar CSV back, parsing ``date``."""
    return pd.read_csv(path, parse_dates=["date"])
