import os

import pandas as pd
import pytest

# MLflow prints a skill hint to stderr on import; keep the gate output pristine.
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from steel_energy.data.timestamps import operational_day, slot_of_day


@pytest.fixture
def valid_frame() -> pd.DataFrame:
    """A small, internally consistent processed frame (three gap-free intervals)."""
    ts = pd.to_datetime(["2018-01-01 00:15", "2018-01-01 00:30", "2018-01-01 00:45"])
    ts_series = pd.Series(ts)
    op_day = operational_day(ts_series)
    df = pd.DataFrame(
        {
            "timestamp": ts_series,
            "operational_day": op_day,
            "slot": slot_of_day(ts_series),
            "Usage_kWh": [3.0, 3.2, 3.1],
            "Lagging_Current_Reactive.Power_kVarh": [2.0, 2.1, 2.0],
            "Leading_Current_Reactive_Power_kVarh": [0.0, 0.0, 0.0],
            "CO2(tCO2)": [0.0, 0.0, 0.0],
            "Lagging_Current_Power_Factor": [70.0, 71.0, 70.5],
            "Leading_Current_Power_Factor": [100.0, 100.0, 100.0],
            "NSM": [900, 1800, 2700],
            "WeekStatus": ["Weekday", "Weekday", "Weekday"],
            "Day_of_week": op_day.dt.day_name(),
            "Load_Type": ["Light_Load", "Light_Load", "Light_Load"],
        }
    )
    return df
