"""The Task B model ladder, scored on validation and frozen to JSON.

The M4 gate (CLAUDE.md, decided 16 Dec 2026) is macro-F1 **on deviating days**
>= 0.35, with overall macro-F1 not falling below the baseline's 0.938. Two
things here exist only to keep that gate honest:

* :func:`frozen_deviating_mask` builds the mask from the schedule rule alone.
  A mask derived from the model under test would shrink as the model improved
  -- a perfect model would be scored on zero rows -- which inverts the metric.
* :func:`classify_verdict` truncates the headline number at six decimals
  instead of rounding it, so a 0.3499999 can never be published as 0.350000
  beside a passing gate (rule 7).

Both variants are run. B1 is a nowcast and B2 is the day-ahead variant, so
their scores answer different questions and are never compared with each other;
the keys carry the variant and the report labels which is which.
"""

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from steel_energy.data.ingest import sha256_file
from steel_energy.evaluation.baseline_report import DEVIATING_MASK_SOURCE
from steel_energy.evaluation.metrics import (
    accuracy,
    encode_labels,
    macro_f1,
    macro_f1_encoded,
    macro_f1_on_subset,
    per_class_f1,
)
from steel_energy.evaluation.stats import block_bootstrap_ci_rows
from steel_energy.evaluation.tracking import git_commit, raw_data_sha256
from steel_energy.features.classify import Variant, build_classify_matrix
from steel_energy.models.baselines_classify import (
    deviating_day_mask,
    schedule_rule_with_holidays,
)
from steel_energy.models.classify_corrected import CorrectedClassifier, fit_corrected
from steel_energy.models.classify_lgbm import fit_lgbm_classifier
from steel_energy.models.classify_logreg import fit_logreg

#: The strongest M2 classification baseline, from reports/baselines_validation.json.
BASELINE_TO_BEAT = DEVIATING_MASK_SOURCE

#: The gate: macro-F1 on deviating days, up from the baseline's 0.196.
DEVIATING_TARGET_F1 = 0.35

#: Overall macro-F1 must not fall below what the rule already achieves.
OVERALL_FLOOR_F1 = 0.938

#: Both variants, day-ahead first: B2 is the one the tariff use case needs.
DEFAULT_VARIANTS: tuple[Variant, ...] = ("B2", "B1")

DEVIATING_METRIC = "macro_f1_deviating_days"
OVERALL_METRIC = "macro_f1"

#: ``(X, y, schedule_prediction, operational_day, seed) -> fitted model``.
#: Stages 1 and 2 ignore the last two but accept them, so the ladder loop has
#: one call shape; stage 3 needs both and raises without them.
Fitter = Callable[[pd.DataFrame, pd.Series, pd.Series | None, pd.Series | None, int], Any]


def _fit_stage1(
    X: pd.DataFrame,
    y: pd.Series,
    schedule_prediction: pd.Series | None,
    operational_day: pd.Series | None,
    seed: int,
) -> Any:
    return fit_logreg(X, y, seed=seed)


def _fit_stage2(
    X: pd.DataFrame,
    y: pd.Series,
    schedule_prediction: pd.Series | None,
    operational_day: pd.Series | None,
    seed: int,
) -> Any:
    return fit_lgbm_classifier(X, y, seed=seed)


def _fit_stage3(
    X: pd.DataFrame,
    y: pd.Series,
    schedule_prediction: pd.Series | None,
    operational_day: pd.Series | None,
    seed: int,
) -> Any:
    if schedule_prediction is None or operational_day is None:
        raise ValueError("stage 3 corrects the schedule rule and needs its prediction")
    return fit_corrected(
        X,
        y,
        operational_day=operational_day,
        schedule_prediction=schedule_prediction,
        seed=seed,
    )


CLASSIFY_LADDER: tuple[tuple[str, Fitter], ...] = (
    ("stage1_logreg", _fit_stage1),
    ("stage2_lgbm", _fit_stage2),
    ("stage3_corrected", _fit_stage3),
)


def frozen_deviating_mask(
    df: pd.DataFrame,
    *,
    schedule_table: pd.DataFrame,
    holidays: set[pd.Timestamp],
) -> "pd.Series[bool]":
    """The deviating-day mask, from the schedule rule and nothing else.

    Always built from :func:`schedule_rule_with_holidays`, never from the model
    being scored: the mask defines the question, so letting a candidate narrow
    it would let a model pass by predicting well on rows it chose itself.
    """
    rule = schedule_rule_with_holidays(df, schedule_table, holidays=holidays)
    return deviating_day_mask(df, rule)


def _deviating_ci(
    true_codes: np.ndarray,
    pred_codes: np.ndarray,
    operational_day: pd.Series,
    selector: np.ndarray,
) -> tuple[float, float]:
    """Bootstrap CI for the deviating-day score, resampling deviating days."""
    if not selector.any():
        return float("nan"), float("nan")
    days = operational_day.to_numpy()[selector]
    true_subset = true_codes[selector]
    pred_subset = pred_codes[selector]
    return block_bootstrap_ci_rows(
        days,
        lambda rows: macro_f1_encoded(true_subset[rows], pred_subset[rows]),
    )


def classify_metrics(
    y_true: pd.Series,
    y_pred: pd.Series,
    *,
    operational_day: pd.Series,
    deviating: "pd.Series[bool]",
) -> dict[str, float]:
    """Overall and deviating-day scores, each with a block-bootstrap interval.

    The deviating-day number is the gate, and on validation it rests on only a
    few days, so it is never reported without its interval.
    """
    true_codes = encode_labels(y_true)
    pred_codes = encode_labels(y_pred)
    selector = np.asarray(deviating, dtype=bool)

    low, high = block_bootstrap_ci_rows(
        operational_day.to_numpy(),
        lambda rows: macro_f1_encoded(true_codes[rows], pred_codes[rows]),
    )
    deviating_low, deviating_high = _deviating_ci(true_codes, pred_codes, operational_day, selector)

    metrics = {
        "accuracy": accuracy(y_true, y_pred),
        OVERALL_METRIC: macro_f1(y_true, y_pred),
        "macro_f1_ci_low": low,
        "macro_f1_ci_high": high,
        DEVIATING_METRIC: macro_f1_on_subset(y_true, y_pred, selector),
        "macro_f1_deviating_ci_low": deviating_low,
        "macro_f1_deviating_ci_high": deviating_high,
        "n_deviating_rows": float(selector.sum()),
        "n_deviating_days": float(operational_day[selector].nunique()),
    }
    metrics.update({f"f1_{label}": score for label, score in per_class_f1(y_true, y_pred).items()})
    return metrics


def _predict(
    model: Any,
    X: pd.DataFrame,
    *,
    operational_day: pd.Series,
    schedule_prediction: pd.Series,
) -> np.ndarray:
    """One prediction call for every stage, whatever the stage needs."""
    if isinstance(model, CorrectedClassifier):
        return model.predict(
            X, operational_day=operational_day, schedule_prediction=schedule_prediction
        )
    return np.asarray(model.predict(X))


def run_classify_ladder(
    processed: pd.DataFrame,
    *,
    train_days: pd.DatetimeIndex,
    score_days: pd.DatetimeIndex,
    holidays: set[pd.Timestamp],
    schedule_table: pd.DataFrame,
    variants: tuple[Variant, ...] = DEFAULT_VARIANTS,
    seed: int = 42,
    predictions_out: dict[str, pd.Series] | None = None,
) -> dict[str, dict[str, float]]:
    """Fit every stage on ``train_days`` and score it on ``score_days``.

    ``schedule_table`` is required rather than derived here: building it reads
    the actual ``Load_Type``, so deriving it from ``processed`` would read the
    locked test split whenever the caller passed the whole frame.
    """
    train = processed[processed["operational_day"].isin(train_days)]
    score = processed[processed["operational_day"].isin(score_days)]
    if train.empty or score.empty:
        raise ValueError("train_days and score_days must both select rows")

    train_rule = schedule_rule_with_holidays(train, schedule_table, holidays=holidays)
    score_rule = schedule_rule_with_holidays(score, schedule_table, holidays=holidays)
    deviating = frozen_deviating_mask(score, schedule_table=schedule_table, holidays=holidays)

    results: dict[str, dict[str, float]] = {}
    for variant in variants:
        X_train, y_train = build_classify_matrix(
            train, holidays=holidays, schedule_table=schedule_table, variant=variant
        )
        X_score, y_score = build_classify_matrix(
            score, holidays=holidays, schedule_table=schedule_table, variant=variant
        )
        for name, fitter in CLASSIFY_LADDER:
            model = fitter(X_train, y_train, train_rule, train["operational_day"], seed)
            predicted = _predict(
                model,
                X_score,
                operational_day=score["operational_day"],
                schedule_prediction=score_rule,
            )
            y_pred = pd.Series(predicted, index=X_score.index)
            key = f"{variant}_{name}"
            results[key] = classify_metrics(
                y_score,
                y_pred,
                operational_day=score["operational_day"],
                deviating=deviating,
            )
            if predictions_out is not None:
                predictions_out[key] = y_pred
    return results


def _truncate6(value: float) -> str:
    """Six decimals, always toward zero: rule 7 forbids rounding into a pass."""
    if math.isnan(value):
        return "nan"
    return f"{math.floor(value * 1_000_000) / 1_000_000:.6f}"


def _variant_of(key: str) -> str:
    return key.split("_", 1)[0]


def classify_verdict(
    results: dict[str, dict[str, float]],
    *,
    baseline: float | None = None,
) -> dict[str, str]:
    """Per-stage keep/drop on the deviating-day score, plus the gate verdict.

    Rule 3's bar at stage 0 is the baseline, per variant: the rule is the same
    for both variants, so each variant's chain starts from the same number. A
    dropped stage does not become the next stage's bar, or a stage could be
    kept for merely improving on a regression.
    """
    verdict: dict[str, str] = {}
    best_so_far: dict[str, float | None] = {}
    for key, metrics in results.items():
        score = metrics[DEVIATING_METRIC]
        variant = _variant_of(key)
        previous = best_so_far.get(variant, baseline)
        verdict[key] = "kept" if previous is None or score > previous else "dropped"
        best_so_far[variant] = score if previous is None else max(previous, score)

    scored = {
        key: metrics[DEVIATING_METRIC]
        for key, metrics in results.items()
        if not pd.isna(metrics[DEVIATING_METRIC])
    }
    if not scored:
        raise ValueError("no ladder stage produced a deviating-day score")

    best_stage = max(scored, key=lambda key: scored[key])
    best_deviating = scored[best_stage]
    overall = results[best_stage][OVERALL_METRIC]

    verdict["best_stage"] = best_stage
    verdict["best_deviating_f1"] = _truncate6(best_deviating)
    verdict["deviating_target_f1"] = f"{DEVIATING_TARGET_F1:.6f}"
    verdict["overall_f1"] = _truncate6(overall)
    verdict["overall_floor_f1"] = f"{OVERALL_FLOOR_F1:.6f}"

    target_met = best_deviating >= DEVIATING_TARGET_F1
    floor_met = overall >= OVERALL_FLOOR_F1
    verdict["deviating_target_met"] = "yes" if target_met else "no"
    verdict["overall_floor_met"] = "yes" if floor_met else "no"
    # Both conditions, because a model that wins the deviating days by wrecking
    # the ordinary ones has not improved the thing anyone would deploy.
    verdict["gate_met"] = "yes" if target_met and floor_met else "no"

    if baseline is not None:
        verdict["baseline_deviating_f1"] = _truncate6(baseline)
        verdict["beats_baseline"] = "yes" if best_deviating > baseline else "no"

    return verdict


def classify_report_meta(
    results: dict[str, dict[str, float]],
    verdict: dict[str, str],
    *,
    schedule_path: Path,
    manifest_path: Path | None = None,
    split: str = "val",
) -> dict[str, str]:
    """Provenance for the frozen classification report."""
    meta = {
        "split": split,
        "git_commit": git_commit(),
        "schedule_sha256": sha256_file(Path(schedule_path)),
        "baseline_to_beat": BASELINE_TO_BEAT,
        "deviating_mask_from": BASELINE_TO_BEAT,
        "stages": json.dumps(sorted(results), sort_keys=True),
        **verdict,
    }
    if manifest_path is not None:
        meta["data_sha256"] = raw_data_sha256(manifest_path) or "unknown"
    return meta
