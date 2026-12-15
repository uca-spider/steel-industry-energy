"""The forecast model ladder, scored on validation and frozen to JSON.

CLAUDE.md rule 3: every stage is compared with the one before it on the same
split, and a stage that does not improve is dropped rather than quietly kept.
Rule 7: the gate verdict records the measured number, whatever it is.

The chosen hyper-parameters are written into the report's ``_meta`` block as a
JSON string. M5 retrains with "the configuration already chosen", and
``mlruns.db`` is git-ignored, so the committed report is the only durable
record of what that configuration was.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from steel_energy.data.ingest import sha256_file
from steel_energy.evaluation.backtest import rolling_origin_forecast
from steel_energy.evaluation.baseline_report import FORECAST_BASELINES, forecast_metrics
from steel_energy.evaluation.metrics import interval_coverage
from steel_energy.evaluation.stats import diebold_mariano
from steel_energy.evaluation.tracking import git_commit, raw_data_sha256
from steel_energy.features.build import build_training_matrix
from steel_energy.models.forecast_lgbm import fit_lgbm, fit_quantile_lgbm
from steel_energy.models.forecast_ridge import fit_ridge
from steel_energy.models.forecast_twostage import fit_two_stage
from steel_energy.models.forecaster import Forecaster, as_predict_fn

#: The strongest M2 baseline, from reports/baselines_validation.json.
BASELINE_TO_BEAT = "forecast_average_profile_4w"

#: 15% below that baseline's validation MAE of 9.698442.
TARGET_MAE = 8.24

#: The P10-P90 interval has to cover this share of actuals to be honest.
COVERAGE_BAND = (0.75, 0.85)

QUANTILE_STAGE = "stage3_lgbm_quantile"

#: Two-sided level for the Diebold-Mariano verdict.
SIGNIFICANCE_ALPHA = 0.05

Fitter = Callable[[pd.DataFrame, pd.Series, dict[str, Any] | None, int], Forecaster]


def _ridge(X: pd.DataFrame, y: pd.Series, params: dict[str, Any] | None, seed: int) -> Forecaster:
    """Ridge takes no LightGBM params; the tuned dict does not apply to it."""
    return fit_ridge(X, y, seed=seed)


def _lgbm(X: pd.DataFrame, y: pd.Series, params: dict[str, Any] | None, seed: int) -> Forecaster:
    return fit_lgbm(X, y, params=params, seed=seed)


def _quantile(
    X: pd.DataFrame, y: pd.Series, params: dict[str, Any] | None, seed: int
) -> Forecaster:
    return fit_quantile_lgbm(X, y, params=params, seed=seed)


def _two_stage(
    X: pd.DataFrame, y: pd.Series, params: dict[str, Any] | None, seed: int
) -> Forecaster:
    return fit_two_stage(X, y, params=params, seed=seed)


LADDER: tuple[tuple[str, Fitter], ...] = (
    ("stage1_ridge", _ridge),
    ("stage2_lgbm_l1", _lgbm),
    (QUANTILE_STAGE, _quantile),
    ("stage4_two_stage", _two_stage),
)


def daily_absolute_errors(scored: pd.DataFrame) -> pd.Series:
    """One mean absolute error per operational day, for the Diebold-Mariano test.

    design.md requires the forecast comparison to run on *daily* errors, so the
    96 intervals of a day collapse to one observation rather than being treated
    as 96 independent ones.
    """
    error = (scored["y_pred"] - scored["y_true"]).abs()
    return error.groupby(scored["operational_day"]).mean()


def compare_daily_errors(errors_a: ArrayLike, errors_b: ArrayLike) -> tuple[float, float]:
    """Diebold-Mariano statistic and p-value; negative means A has lower loss."""
    return diebold_mariano(np.asarray(errors_a, dtype=float), np.asarray(errors_b, dtype=float))


def run_ladder(
    processed: pd.DataFrame,
    *,
    train_days: pd.DatetimeIndex,
    score_days: pd.DatetimeIndex,
    holidays: set[pd.Timestamp],
    schedule_table: pd.DataFrame,
    tuned_params: dict[str, Any] | None = None,
    seed: int = 42,
    scored_out: dict[str, pd.DataFrame] | None = None,
) -> dict[str, dict[str, float]]:
    """Fit every ladder stage on ``train_days`` and score it on ``score_days``.

    Scoring goes through :func:`rolling_origin_forecast`, so the 23:45 cutoff
    holds by construction rather than by the caller remembering it.

    ``schedule_table`` is required on purpose. It used to fall back to
    :func:`build_schedule_table` over the whole frame, but that derives the
    tariff period from the modal *actual* ``Load_Type`` -- banned as a forecast
    feature by rule 2 -- and would have read the locked test split to do it.
    Callers pass the committed table.

    Pass ``scored_out`` to receive each stage's scored frame, which is what
    the mandatory error analysis runs on.
    """
    table = schedule_table

    X_train, y_train = build_training_matrix(
        processed, train_days, holidays=holidays, schedule_table=table
    )
    # The harness may only see days up to the last scored one.
    usable = processed[processed["operational_day"] <= score_days[-1]]

    # The baseline is scored through the same harness so the Diebold-Mariano
    # comparison the spec mandates has a like-for-like opponent.
    baseline_scored = rolling_origin_forecast(
        usable, score_days, FORECAST_BASELINES[BASELINE_TO_BEAT]
    )
    baseline_daily = daily_absolute_errors(baseline_scored)

    results: dict[str, dict[str, float]] = {}
    previous_daily: pd.Series | None = None
    for name, fitter in LADDER:
        model = fitter(X_train, y_train, tuned_params, seed)
        predict_fn = as_predict_fn(model, holidays=holidays, schedule_table=table)
        scored = rolling_origin_forecast(usable, score_days, predict_fn)
        metrics = forecast_metrics(scored)

        # A lower MAE is not a result until the spec's own test says it is.
        daily = daily_absolute_errors(scored)
        statistic, p_value = compare_daily_errors(daily, baseline_daily)
        metrics["dm_vs_baseline_stat"] = statistic
        metrics["dm_vs_baseline_p"] = p_value
        if previous_daily is not None:
            statistic, p_value = compare_daily_errors(daily, previous_daily)
            metrics["dm_vs_previous_stat"] = statistic
            metrics["dm_vs_previous_p"] = p_value
        previous_daily = daily

        if name == QUANTILE_STAGE:
            X_score, y_score = build_training_matrix(
                usable, score_days, holidays=holidays, schedule_table=table
            )
            quantiles = model.predict_quantiles(X_score)  # type: ignore[attr-defined]
            metrics["coverage_p10_p90"] = interval_coverage(
                y_score, quantiles["p10"], quantiles["p90"]
            )

        results[name] = metrics
        if scored_out is not None:
            scored_out[name] = scored

    return results


def ladder_verdict(
    results: dict[str, dict[str, float]],
    *,
    baseline_mae: float | None = None,
) -> dict[str, str]:
    """Per-stage keep/drop, plus the gate verdict. Never rounds in our favour."""
    verdict: dict[str, str] = {}
    # Rule 3's bar at stage 0 is the strongest baseline, not "anything goes":
    # without it the first stage is kept unconditionally and the frozen report
    # says "kept" beside a model that loses to the baseline it must beat.
    previous: float | None = baseline_mae
    for name, _ in LADDER:
        if name not in results:
            continue
        mae_value = results[name]["mae"]
        verdict[name] = "kept" if previous is None or mae_value < previous else "dropped"
        # A dropped stage is not the thing the next one has to beat: the bar
        # stays at the best result so far, or no stage could be kept by
        # merely improving on a regression.
        previous = mae_value if previous is None else min(previous, mae_value)

    scored = {name: results[name]["mae"] for name, _ in LADDER if name in results}
    if not scored:
        raise ValueError("no ladder stage was scored")
    best_stage = min(scored, key=lambda name: scored[name])
    best_mae = scored[best_stage]

    verdict["best_stage"] = best_stage
    verdict["best_mae"] = f"{best_mae:.6f}"
    verdict["target_mae"] = f"{TARGET_MAE:.6f}"
    verdict["gate_met"] = "yes" if best_mae <= TARGET_MAE else "no"

    if baseline_mae is not None:
        verdict["baseline_mae"] = f"{baseline_mae:.6f}"
        verdict["beats_baseline"] = "yes" if best_mae < baseline_mae else "no"
        # A lower point MAE beside a p-value of 0.40 is two facts that argue
        # against each other. design.md mandates the Diebold-Mariano test, so
        # its answer is recorded next to the point comparison, not under it.
        p_value = results[best_stage].get("dm_vs_baseline_p")
        if p_value is not None and not pd.isna(p_value):
            verdict["beats_baseline_p"] = f"{p_value:.6f}"
            verdict["beats_baseline_significant"] = "yes" if p_value < SIGNIFICANCE_ALPHA else "no"

    coverage = results.get(QUANTILE_STAGE, {}).get("coverage_p10_p90")
    if coverage is None or pd.isna(coverage):
        verdict["coverage_in_band"] = "unknown"
    else:
        low, high = COVERAGE_BAND
        verdict["coverage_p10_p90"] = f"{coverage:.6f}"
        verdict["coverage_in_band"] = "yes" if low <= coverage <= high else "no"

    return verdict


def forecast_report_meta(
    results: dict[str, dict[str, float]],
    verdict: dict[str, str],
    *,
    tuned_params: dict[str, Any] | None,
    schedule_path: Path,
    manifest_path: Path | None = None,
    split: str = "val",
) -> dict[str, str]:
    """Provenance for the frozen forecast report, including the tuned params."""
    meta = {
        "split": split,
        "git_commit": git_commit(),
        "schedule_sha256": sha256_file(Path(schedule_path)),
        "baseline_to_beat": BASELINE_TO_BEAT,
        "tuned_params": json.dumps(tuned_params or {}, sort_keys=True),
        **verdict,
    }
    if manifest_path is not None:
        meta["data_sha256"] = raw_data_sha256(manifest_path) or "unknown"
    return meta


def frozen_baseline_mae(
    reports_dir: Path,
    name: str = "baselines_validation.json",
) -> float | None:
    """The frozen validation MAE of :data:`BASELINE_TO_BEAT`, if it is on disk.

    Reading it from the committed M2 report rather than hard-coding it keeps
    rule 3's comparison anchored to the number that was actually frozen.
    """
    path = Path(reports_dir) / name
    if not path.is_file():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    entry = report.get(BASELINE_TO_BEAT)
    if not entry or entry.get("mae") is None:
        return None
    return float(entry["mae"])
