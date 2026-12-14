"""Score every M2 baseline on one split and freeze the numbers.

These are the numbers every later model has to beat on the same split
(CLAUDE.md rule #3). Forecast baselines are scored through the rolling-origin
harness, so they are subject to the 23:45 cutoff by construction; the frame is
first trimmed to the split's last day, so no code path here can reach the
locked test period.
"""

import json
import math
from functools import partial
from pathlib import Path

import pandas as pd

from steel_energy.data.holidays_kr import load_holidays
from steel_energy.evaluation.backtest import PredictFn, rolling_origin_forecast
from steel_energy.evaluation.metrics import (
    accuracy,
    daily_total_mae,
    macro_f1,
    macro_f1_on_subset,
    mae,
    rmse,
    wape,
)
from steel_energy.evaluation.splits import SPLIT_RANGES, Split, operational_days, select_split
from steel_energy.models.baselines_classify import (
    deviating_day_mask,
    majority_class,
    schedule_rule,
    schedule_rule_with_holidays,
)
from steel_energy.models.baselines_forecast import average_profile, last_week, yesterday
from steel_energy.models.schedule import load_schedule_table

FORECAST_BASELINES: dict[str, PredictFn] = {
    "forecast_yesterday": yesterday,
    "forecast_last_week": last_week,
    "forecast_average_profile_4w": partial(average_profile, weeks=4),
}

CLASSIFY_BASELINES = (
    "classify_majority",
    "classify_schedule",
    "classify_schedule_holidays",
)

PRIMARY_METRIC: dict[str, str] = {
    **dict.fromkeys(FORECAST_BASELINES, "mae"),
    **dict.fromkeys(CLASSIFY_BASELINES, "macro_f1"),
}


def _forecast_metrics(scored: pd.DataFrame) -> dict[str, float]:
    return {
        "mae": mae(scored["y_true"], scored["y_pred"]),
        "rmse": rmse(scored["y_true"], scored["y_pred"]),
        "wape": wape(scored["y_true"], scored["y_pred"]),
        "daily_total_mae": daily_total_mae(
            scored["operational_day"], scored["y_true"], scored["y_pred"]
        ),
    }


def _classify_metrics(
    y_true: pd.Series,
    y_pred: pd.Series,
    deviating: pd.Series,
) -> dict[str, float]:
    return {
        "accuracy": accuracy(y_true, y_pred),
        "macro_f1": macro_f1(y_true, y_pred),
        "macro_f1_deviating_days": macro_f1_on_subset(y_true, y_pred, deviating),
    }


def evaluate_baselines(
    processed: pd.DataFrame,
    *,
    split: Split = Split.VAL,
    holidays_path: Path,
    schedule_path: Path,
    unlock_test: bool = False,
) -> dict[str, dict[str, float]]:
    """Score all Task-A and Task-B baselines on ``split``."""
    _, split_end = SPLIT_RANGES[split]
    usable = processed[processed["operational_day"] <= split_end]
    target = select_split(processed, split, unlock_test=unlock_test)
    days = operational_days(target)

    results: dict[str, dict[str, float]] = {
        name: _forecast_metrics(rolling_origin_forecast(usable, days, predict_fn))
        for name, predict_fn in FORECAST_BASELINES.items()
    }

    table = load_schedule_table(schedule_path)
    holidays = set(load_holidays(holidays_path)["date"])
    y_true = target["Load_Type"]
    predictions = {
        "classify_majority": majority_class(target),
        "classify_schedule": schedule_rule(target, table),
        "classify_schedule_holidays": schedule_rule_with_holidays(target, table, holidays),
    }
    # The deviating days are the ones the plain calendar rule gets wrong; every
    # classifier is scored on that same fixed subset so the numbers compare.
    deviating = deviating_day_mask(target, predictions["classify_schedule"])
    for name, y_pred in predictions.items():
        results[name] = _classify_metrics(y_true, y_pred, deviating)

    return results


def write_baseline_report(results: dict[str, dict[str, float]], path: Path) -> Path:
    """Write ``results`` to ``path`` as pretty-printed JSON and return the path.

    Undefined metrics (NaN) are written as ``null``, so the committed report is
    always strict, portable JSON.
    """
    serialisable = {
        name: {
            metric: (value if math.isfinite(value) else None) for metric, value in metrics.items()
        }
        for name, metrics in results.items()
    }
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(serialisable, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out
