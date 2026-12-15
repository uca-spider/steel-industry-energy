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
    compare_daily_errors,
    daily_absolute_errors,
    forecast_report_meta,
    ladder_verdict,
    run_ladder,
)
from steel_energy.models.schedule import build_schedule_table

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

    results = run_ladder(
        df,
        train_days=train_days,
        score_days=score_days,
        holidays=set(),
        schedule_table=build_schedule_table(df),
    )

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


def test_the_baseline_is_the_bar_the_first_stage_has_to_clear() -> None:
    """CLAUDE.md rule 3: a stage that loses to the strongest baseline is dropped.

    Without this the first stage is "kept" unconditionally, and the frozen
    report says "kept" next to a model that loses to the thing it must beat.
    """
    results = _fake_results({"stage1_ridge": 11.451, "stage2_lgbm_l1": 8.994})

    verdict = ladder_verdict(results, baseline_mae=9.698442)

    assert verdict["stage1_ridge"] == "dropped"
    assert verdict["stage2_lgbm_l1"] == "kept"


def test_daily_absolute_errors_are_one_value_per_day() -> None:
    scored = pd.DataFrame(
        {
            "operational_day": [START] * 2 + [START + pd.Timedelta(days=1)] * 2,
            "y_true": [10.0, 10.0, 10.0, 10.0],
            "y_pred": [12.0, 14.0, 11.0, 11.0],
        }
    )

    errors = daily_absolute_errors(scored)

    assert list(errors) == [3.0, 1.0]


def test_significance_marks_an_indistinguishable_improvement() -> None:
    """A 2% MAE gap on 30 days is not a result. The spec's own test says so."""
    rng = pd.Series(range(30)).to_numpy() % 7
    stage = 9.0 + rng
    baseline = 9.2 + rng

    statistic, p_value = compare_daily_errors(stage, baseline)

    assert statistic < 0.0  # the stage has the smaller loss
    assert p_value < 0.05  # a consistent 0.2 shift on every day is detectable


def test_beating_the_baseline_records_whether_it_is_significant() -> None:
    """A point-MAE win next to p=0.40 is a misleading pair of facts.

    CLAUDE.md rule 7: the report says what the evidence supports, so the
    significance verdict sits beside the point comparison.
    """
    results = _fake_results({"stage1_ridge": 8.8})
    results["stage1_ridge"]["dm_vs_baseline_p"] = 0.3995

    verdict = ladder_verdict(results, baseline_mae=9.698442)

    assert verdict["beats_baseline"] == "yes"
    assert verdict["beats_baseline_significant"] == "no"
    assert verdict["beats_baseline_p"] == "0.399500"
