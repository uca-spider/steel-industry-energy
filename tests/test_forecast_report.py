"""The ladder: each stage is scored on validation and kept only if it improved.

CLAUDE.md rule 3 makes the comparison mandatory and rule 7 makes the verdict
honest, so the verdict is computed and frozen, never asserted in prose.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from steel_energy.evaluation.backtest import SLOTS_PER_DAY
from steel_energy.evaluation.forecast_report import (
    BASELINE_TO_BEAT,
    LADDER,
    TARGET_MAE,
    forecast_report_meta,
    ladder_verdict,
    run_ladder,
)

START = pd.Timestamp("2018-01-01")  # a Monday
STAGE_NAMES = [name for name, _ in LADDER]


def _usage(day: pd.Timestamp, slot: int) -> float:
    if day.day_name() == "Sunday":
        return 3.0
    return 3.0 if slot < 24 else 55.0 + 0.1 * slot


def _processed(n_days: int = 75) -> pd.DataFrame:
    rows = []
    for offset in range(n_days):
        day = START + pd.Timedelta(days=offset)
        for slot in range(SLOTS_PER_DAY):
            usage = _usage(day, slot)
            rows.append(
                {
                    "timestamp": day + pd.Timedelta(minutes=15 * (slot + 1)),
                    "operational_day": day,
                    "slot": slot,
                    "Usage_kWh": usage,
                    "Lagging_Current_Reactive.Power_kVarh": 2.0,
                    "Leading_Current_Reactive_Power_kVarh": 0.5,
                    "Lagging_Current_Power_Factor": 90.0,
                    "Leading_Current_Power_Factor": 100.0,
                    "Load_Type": "Maximum_Load" if usage > 10 else "Light_Load",
                }
            )
    return pd.DataFrame(rows)


def _fake_results(maes: dict[str, float]) -> dict[str, dict[str, float]]:
    return {name: {"mae": maes[name]} for name in STAGE_NAMES if name in maes}


def test_the_target_and_baseline_match_the_frozen_gate() -> None:
    assert pytest.approx(8.24) == TARGET_MAE
    assert BASELINE_TO_BEAT == "forecast_average_profile_4w"


def test_run_ladder_scores_every_stage(tmp_path: Path) -> None:
    df = _processed()
    train_days = pd.DatetimeIndex([START + pd.Timedelta(days=d) for d in range(60)])
    score_days = pd.DatetimeIndex([START + pd.Timedelta(days=d) for d in range(60, 75)])

    results = run_ladder(df, train_days=train_days, score_days=score_days, holidays=set())

    assert set(results) == set(STAGE_NAMES)
    for name, metrics in results.items():
        assert pd.notna(metrics["mae"]), name
        assert metrics["mae"] >= 0.0
    assert "coverage_p10_p90" in results["stage3_lgbm_quantile"]


def test_verdict_drops_a_stage_that_does_not_improve() -> None:
    results = _fake_results(
        {
            "stage1_ridge": 10.0,
            "stage2_lgbm_l1": 12.0,
            "stage3_lgbm_quantile": 9.0,
            "stage4_two_stage": 9.5,
        }
    )

    verdict = ladder_verdict(results)

    assert verdict["stage1_ridge"] == "kept"
    assert verdict["stage2_lgbm_l1"] == "dropped"
    assert verdict["stage3_lgbm_quantile"] == "kept"
    assert verdict["stage4_two_stage"] == "dropped"


def test_verdict_reports_the_gate_honestly() -> None:
    results = _fake_results({"stage1_ridge": 9.0, "stage2_lgbm_l1": 9.5})

    verdict = ladder_verdict(results)

    assert verdict["gate_met"] == "no"
    assert verdict["best_stage"] == "stage1_ridge"
    assert verdict["best_mae"] == "9.000000"


def test_verdict_confirms_a_gate_that_is_met() -> None:
    verdict = ladder_verdict(_fake_results({"stage1_ridge": 8.0}))

    assert verdict["gate_met"] == "yes"


def test_coverage_outside_the_band_is_reported() -> None:
    results = _fake_results({"stage1_ridge": 8.0})
    results["stage3_lgbm_quantile"] = {"mae": 8.0, "coverage_p10_p90": 0.5}

    verdict = ladder_verdict(results)

    assert verdict["coverage_in_band"] == "no"


def test_meta_carries_the_tuned_params(tmp_path: Path) -> None:
    schedule = tmp_path / "schedule.csv"
    schedule.write_text("x\n", encoding="utf-8")
    results = _fake_results({"stage1_ridge": 8.0})

    meta = forecast_report_meta(
        results,
        ladder_verdict(results),
        tuned_params={"num_leaves": 63},
        schedule_path=schedule,
        manifest_path=None,
    )

    assert json.loads(meta["tuned_params"]) == {"num_leaves": 63}
    assert meta["split"] == "val"
    assert meta["best_stage"] == "stage1_ridge"
