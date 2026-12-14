"""Score every M2 baseline on one split and freeze the numbers.

These are the numbers every later model has to beat on the same split
(CLAUDE.md rule #3). Forecast baselines are scored through the rolling-origin
harness, so they are subject to the 23:45 cutoff by construction; the frame is
first trimmed to the split's last day, so no code path here can reach the
locked test period.
"""

import json
import math
from collections.abc import Iterable
from functools import partial
from pathlib import Path

import pandas as pd

from steel_energy.data.holidays_kr import load_holidays
from steel_energy.data.ingest import sha256_file
from steel_energy.evaluation.backtest import PredictFn, rolling_origin_forecast
from steel_energy.evaluation.metrics import (
    accuracy,
    daily_total_mae,
    encode_labels,
    macro_f1,
    macro_f1_encoded,
    macro_f1_on_subset,
    mae,
    rmse,
    wape,
)
from steel_energy.evaluation.splits import SPLIT_RANGES, Split, operational_days, select_split
from steel_energy.evaluation.stats import block_bootstrap_ci_rows
from steel_energy.evaluation.tracking import git_commit, raw_data_sha256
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

#: Which rule's mistakes define the "deviating days" subset. It is the
#: strongest calendar baseline, so the subset is the genuinely hard days
#: rather than the ones a weaker rule already fails on.
DEVIATING_MASK_SOURCE = "classify_schedule_holidays"

#: Reserved top-level key holding the report's provenance.
META_KEY = "_meta"

#: Metrics where a larger number is better.
HIGHER_IS_BETTER = frozenset({"accuracy", "macro_f1", "macro_f1_deviating_days"})

PRIMARY_METRIC: dict[str, str] = {
    **dict.fromkeys(FORECAST_BASELINES, "mae"),
    **dict.fromkeys(CLASSIFY_BASELINES, "macro_f1"),
}


def _forecast_metrics(scored: pd.DataFrame) -> dict[str, float]:
    y_true = scored["y_true"].to_numpy(dtype=float)
    y_pred = scored["y_pred"].to_numpy(dtype=float)
    low, high = block_bootstrap_ci_rows(
        scored["operational_day"].to_numpy(),
        lambda rows: mae(y_true[rows], y_pred[rows]),
    )
    return {
        "mae": mae(scored["y_true"], scored["y_pred"]),
        "mae_ci_low": low,
        "mae_ci_high": high,
        "rmse": rmse(scored["y_true"], scored["y_pred"]),
        "wape": wape(scored["y_true"], scored["y_pred"]),
        "daily_total_mae": daily_total_mae(
            scored["operational_day"], scored["y_true"], scored["y_pred"]
        ),
    }


def _classify_metrics(
    operational_day: pd.Series,
    y_true: pd.Series,
    y_pred: pd.Series,
    deviating: pd.Series,
) -> dict[str, float]:
    true_codes = encode_labels(y_true)
    pred_codes = encode_labels(y_pred)
    low, high = block_bootstrap_ci_rows(
        operational_day.to_numpy(),
        lambda rows: macro_f1_encoded(true_codes[rows], pred_codes[rows]),
    )
    return {
        "accuracy": accuracy(y_true, y_pred),
        "macro_f1": macro_f1(y_true, y_pred),
        "macro_f1_ci_low": low,
        "macro_f1_ci_high": high,
        "macro_f1_deviating_days": macro_f1_on_subset(y_true, y_pred, deviating),
    }


def strongest_baseline(
    results: dict[str, dict[str, float]],
    names: Iterable[str],
    metric: str,
) -> str:
    """The baseline a later model has to beat: lowest error, or highest score.

    CLAUDE.md rule #3 only bites if "the strongest baseline" is written down
    rather than assumed, so this is recorded in the frozen report.
    """
    candidates = [name for name in names if name in results]
    if not candidates:
        raise ValueError("no candidate baselines to compare")
    lower_is_better = metric not in HIGHER_IS_BETTER
    return min(
        candidates,
        key=lambda name: results[name][metric] if lower_is_better else -results[name][metric],
    )


def report_meta(
    results: dict[str, dict[str, float]],
    *,
    split: str,
    schedule_path: Path,
    manifest_path: Path | None = None,
) -> dict[str, str]:
    """Provenance for the frozen report: what was scored, against what."""
    meta = {
        "split": split,
        "git_commit": git_commit(),
        "schedule_sha256": sha256_file(Path(schedule_path)),
        "deviating_mask_from": DEVIATING_MASK_SOURCE,
        "strongest_forecast": strongest_baseline(results, FORECAST_BASELINES, "mae"),
        "strongest_classify": strongest_baseline(results, CLASSIFY_BASELINES, "macro_f1"),
    }
    if manifest_path is not None:
        meta["data_sha256"] = raw_data_sha256(manifest_path) or "unknown"
    return meta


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
    # Deviating days are the ones the *strongest* calendar rule still gets
    # wrong; every classifier is scored on that same fixed subset so the
    # numbers compare, and the report records which rule defined it.
    deviating = deviating_day_mask(target, predictions[DEVIATING_MASK_SOURCE])
    for name, y_pred in predictions.items():
        results[name] = _classify_metrics(target["operational_day"], y_true, y_pred, deviating)

    return results


def write_baseline_report(
    results: dict[str, dict[str, float]],
    path: Path,
    *,
    meta: dict[str, str] | None = None,
) -> Path:
    """Write ``results`` to ``path`` as pretty-printed JSON and return the path.

    Undefined metrics (NaN) are written as ``null``, so the committed report is
    always strict, portable JSON. Provenance goes under the ``_meta`` key.
    """
    serialisable: dict[str, object] = {
        name: {
            metric: (value if math.isfinite(value) else None) for metric, value in metrics.items()
        }
        for name, metrics in results.items()
    }
    if meta is not None:
        serialisable[META_KEY] = dict(meta)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(serialisable, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out
