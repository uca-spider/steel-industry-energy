"""Generate `mini_steel.csv`: a tiny fixture matching the real file's layout.

Two operational days (Mon 2018-01-01, Tue 2018-01-02), 96 rows each: the 95
rows 00:15..23:45 dated that day, then a 00:00 row dated the *same* day (really
24:00 / next-day midnight), exactly as the UCI file is laid out. Written with a
BOM and the raw `%d/%m/%Y %H:%M` date format. Run this module to (re)create the
committed CSV next to it.
"""

from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

COLUMNS = [
    "date",
    "Usage_kWh",
    "Lagging_Current_Reactive.Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh",
    "CO2(tCO2)",
    "Lagging_Current_Power_Factor",
    "Leading_Current_Power_Factor",
    "NSM",
    "WeekStatus",
    "Day_of_week",
    "Load_Type",
]


def build() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for day in (datetime(2018, 1, 1), datetime(2018, 1, 2)):
        day_of_week = day.strftime("%A")
        week_status = "Weekend" if day.weekday() >= 5 else "Weekday"
        offsets = [timedelta(minutes=15 * k) for k in range(1, 96)]  # 00:15 .. 23:45
        offsets.append(timedelta(0))  # 00:00 row, dated the same day
        for off in offsets:
            clock = day + off
            nsm = int(off.total_seconds())
            rows.append(
                {
                    "date": clock.strftime("%d/%m/%Y %H:%M"),
                    "Usage_kWh": 3.0,
                    "Lagging_Current_Reactive.Power_kVarh": 2.0,
                    "Leading_Current_Reactive_Power_kVarh": 0.0,
                    "CO2(tCO2)": 0.0,
                    "Lagging_Current_Power_Factor": 70.0,
                    "Leading_Current_Power_Factor": 100.0,
                    "NSM": nsm,
                    "WeekStatus": week_status,
                    "Day_of_week": day_of_week,
                    "Load_Type": "Light_Load",
                }
            )
    return pd.DataFrame(rows, columns=COLUMNS)


def main() -> None:
    out = Path(__file__).with_name("mini_steel.csv")
    build().to_csv(out, index=False, encoding="utf-8-sig")
    print(f"wrote {out} ({len(build())} rows)")


if __name__ == "__main__":
    main()
