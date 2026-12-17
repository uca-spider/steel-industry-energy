"""The classification ladder, its frozen deviating mask, and the gate verdict.

The M4 gate is scored on deviating days only, so the two things that can
quietly invalidate it are the mask (if it came from the model under test) and
the formatting of the headline number (if it rounded up into a pass). Both get
a test of their own here.
"""

import math

import pandas as pd
import pytest

from steel_energy.evaluation.backtest import SLOTS_PER_DAY
from steel_energy.evaluation.classify_report import (
    CLASSIFY_LADDER,
    DEVIATING_TARGET_F1,
    OVERALL_FLOOR_F1,
    classify_metrics,
    classify_verdict,
    frozen_deviating_mask,
    run_classify_ladder,
)
from steel_energy.models.baselines_classify import (
    deviating_day_mask,
    schedule_rule_with_holidays,
)
from steel_energy.models.schedule import build_schedule_table

START = pd.Timestamp("2018-03-05")  # a Monday
DEVIANT_OFFSET = 7


def _label(slot: int) -> str:
    if slot < 32:
        return "Light_Load"
    return "Medium_Load" if slot < 64 else "Maximum_Load"


def _frame(n_days: int = 14) -> pd.DataFrame:
    """A regular schedule, except day ``DEVIANT_OFFSET``, which runs flat out."""
    rows = []
    for offset in range(n_days):
        day = START + pd.Timedelta(days=offset)
        for slot in range(SLOTS_PER_DAY):
            label = "Maximum_Load" if offset == DEVIANT_OFFSET else _label(slot)
            rows.append(
                {
                    "timestamp": day + pd.Timedelta(minutes=15 * (slot + 1)),
                    "operational_day": day,
                    "slot": slot,
                    "NSM": slot * 900,
                    "Load_Type": label,
                }
            )
    return pd.DataFrame(rows)


def test_the_mask_comes_from_the_rule_not_the_model() -> None:
    """A model that is never wrong must not shrink the mask it is scored on."""
    df = _frame()
    table = build_schedule_table(df)

    mask = frozen_deviating_mask(df, schedule_table=table, holidays=set())

    # What a perfect model would have produced, had the mask been allowed to
    # read it: nothing deviates, so the gate would be scored on zero rows.
    perfect = deviating_day_mask(df, df["Load_Type"])
    assert not perfect.any()

    expected = deviating_day_mask(df, schedule_rule_with_holidays(df, table, holidays=set()))
    assert mask.tolist() == expected.tolist()
    assert mask.sum() == SLOTS_PER_DAY  # the one deviant day, all 96 rows


def test_an_empty_deviating_mask_gives_nan_not_zero() -> None:
    df = _frame()
    y_true = df["Load_Type"]

    metrics = classify_metrics(
        y_true,
        y_true,
        operational_day=df["operational_day"],
        deviating=pd.Series(False, index=df.index),
    )

    assert math.isnan(metrics["macro_f1_deviating_days"])
    assert math.isnan(metrics["macro_f1_deviating_ci_low"])
    assert math.isnan(metrics["macro_f1_deviating_ci_high"])
    assert metrics["macro_f1"] == pytest.approx(1.0)
    assert metrics["f1_Light_Load"] == pytest.approx(1.0)


def _results(deviating_f1: float, overall_f1: float) -> dict[str, dict[str, float]]:
    return {"B2_stage1_logreg": {"macro_f1_deviating_days": deviating_f1, "macro_f1": overall_f1}}


def test_the_baseline_is_the_bar_the_first_stage_must_clear() -> None:
    verdict = classify_verdict(_results(0.15, 0.90), baseline=0.196)

    assert verdict["B2_stage1_logreg"] == "dropped"


def test_the_gate_needs_both_conditions() -> None:
    assert DEVIATING_TARGET_F1 == 0.35
    assert OVERALL_FLOOR_F1 == 0.938

    below_floor = classify_verdict(_results(0.40, 0.90), baseline=0.196)
    assert below_floor["overall_floor_met"] == "no"
    assert below_floor["gate_met"] == "no"

    both = classify_verdict(_results(0.40, 0.94), baseline=0.196)
    assert both["overall_floor_met"] == "yes"
    assert both["gate_met"] == "yes"


def test_the_verdict_reports_the_measured_number() -> None:
    """A hair under the target stays under it, in the number and the verdict."""
    verdict = classify_verdict(_results(0.3499999, 0.94), baseline=0.196)

    assert verdict["best_deviating_f1"] == "0.349999"
    assert verdict["gate_met"] == "no"


def _full_frame(n_days: int = 28) -> pd.DataFrame:
    """Both variants need the electrical columns present; every 7th day deviates."""
    rows = []
    for offset in range(n_days):
        day = START + pd.Timedelta(days=offset)
        deviant = offset % 7 == DEVIANT_OFFSET % 7
        for slot in range(SLOTS_PER_DAY):
            label = "Maximum_Load" if deviant else _label(slot)
            usage = {"Light_Load": 3.0, "Medium_Load": 30.0, "Maximum_Load": 70.0}[label]
            rows.append(
                {
                    "timestamp": day + pd.Timedelta(minutes=15 * (slot + 1)),
                    "operational_day": day,
                    "slot": slot,
                    "NSM": slot * 900,
                    "Usage_kWh": usage,
                    "CO2(tCO2)": usage * 0.0004,
                    "Lagging_Current_Reactive.Power_kVarh": 2.0,
                    "Leading_Current_Reactive_Power_kVarh": 0.5,
                    "Lagging_Current_Power_Factor": 70.0,
                    "Leading_Current_Power_Factor": 100.0,
                    "Load_Type": label,
                }
            )
    return pd.DataFrame(rows)


def test_the_ladder_scores_every_stage_of_every_variant_on_the_frozen_mask() -> None:
    """End to end: stage 3 needs the day column and the rule's own prediction."""
    df = _full_frame()
    days = pd.DatetimeIndex(sorted(df["operational_day"].unique()))
    train_days, score_days = days[:21], days[21:]
    table = build_schedule_table(df[df["operational_day"].isin(train_days)])

    results = run_classify_ladder(
        df,
        train_days=train_days,
        score_days=score_days,
        holidays=set(),
        schedule_table=table,
    )

    assert set(results) == {
        f"{variant}_{stage}" for variant in ("B1", "B2") for stage, _ in CLASSIFY_LADDER
    }
    # Day 28-7+... one of the seven scored days deviates, so the mask is not empty
    # and every stage got a real deviating-day score rather than NaN.
    for key, metrics in results.items():
        assert metrics["n_deviating_days"] == 1.0, key
        assert not math.isnan(metrics["macro_f1_deviating_days"]), key
