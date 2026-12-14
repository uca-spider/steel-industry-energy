"""Baseline report: every M2 baseline scored on the validation split."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from steel_energy.data.holidays_kr import write_holidays_csv
from steel_energy.evaluation.baseline_report import (
    CLASSIFY_BASELINES,
    FORECAST_BASELINES,
    evaluate_baselines,
    write_baseline_report,
)
from steel_energy.models.schedule import build_schedule_table, write_schedule_table

SLOTS = 96
START = pd.Timestamp("2018-08-01")
END = pd.Timestamp("2018-09-30")
DEVIATING_DAY = pd.Timestamp("2018-09-10")  # a Monday that breaks the calendar pattern


def _label(day: pd.Timestamp, slot: int) -> str:
    name = day.day_name()
    if name == "Sunday":
        return "Light_Load"
    if name == "Saturday":
        return "Medium_Load"
    return "Maximum_Load" if slot >= 32 else "Light_Load"


def _make_processed(end: pd.Timestamp = END) -> pd.DataFrame:
    days = pd.date_range(START, end, freq="D")
    rows = []
    for day in days:
        for slot in range(SLOTS):
            rows.append(
                {
                    "timestamp": day + pd.Timedelta(minutes=15 * (slot + 1)),
                    "operational_day": day,
                    "slot": slot,
                    "Usage_kWh": 10.0 + slot + day.day_of_week,
                    "Load_Type": _label(day, slot),
                }
            )
    df = pd.DataFrame(rows)
    # One validation day that breaks the calendar pattern, so the schedule rule
    # has deviating days to be scored on.
    df.loc[df["operational_day"] == DEVIATING_DAY, "Load_Type"] = "Medium_Load"
    return df


def _external_files(processed: pd.DataFrame, tmp_path: Path) -> tuple[Path, Path]:
    holidays_path = write_holidays_csv(
        pd.DataFrame({"date": [pd.Timestamp("2018-08-15")], "name": ["Liberation Day"]}),
        tmp_path / "kr_holidays_2018.csv",
    )
    train = processed[processed["operational_day"] <= pd.Timestamp("2018-08-31")]
    schedule_path = write_schedule_table(
        build_schedule_table(train), tmp_path / "tariff_periods.csv"
    )
    return holidays_path, schedule_path


def test_evaluate_baselines_returns_all_baselines(tmp_path: Path) -> None:
    processed = _make_processed()
    holidays_path, schedule_path = _external_files(processed, tmp_path)

    results = evaluate_baselines(
        processed,
        holidays_path=holidays_path,
        schedule_path=schedule_path,
    )

    assert set(results) == set(FORECAST_BASELINES) | set(CLASSIFY_BASELINES)
    for name in FORECAST_BASELINES:
        assert np.isfinite(results[name]["mae"])
    for name in CLASSIFY_BASELINES:
        assert np.isfinite(results[name]["macro_f1"])
    # DEVIATING_DAY makes the calendar rule wrong, so the deviating-day score
    # is defined rather than NaN.
    assert np.isfinite(results["classify_schedule"]["macro_f1_deviating_days"])


def test_evaluate_baselines_never_reads_the_test_split(tmp_path: Path) -> None:
    processed = _make_processed(end=pd.Timestamp("2018-10-31"))
    holidays_path, schedule_path = _external_files(processed, tmp_path)
    poisoned = processed.copy()
    october = poisoned["operational_day"] >= pd.Timestamp("2018-10-01")
    poisoned.loc[october, "Usage_kWh"] = 1e9

    clean = evaluate_baselines(processed, holidays_path=holidays_path, schedule_path=schedule_path)
    after = evaluate_baselines(poisoned, holidays_path=holidays_path, schedule_path=schedule_path)

    assert set(clean) == set(after)
    for name, metrics in clean.items():
        assert metrics == pytest.approx(after[name], nan_ok=True)


def test_write_and_read_report_round_trip(tmp_path: Path) -> None:
    results = {"yesterday": {"mae": 1.5, "rmse": 2.0}}

    path = write_baseline_report(results, tmp_path / "baselines_validation.json")

    assert json.loads(path.read_text(encoding="utf-8")) == results
