"""Command-line interface for steel-energy."""

import math
from pathlib import Path
from typing import cast

import pandas as pd
import typer

from steel_energy.config import DataConfig, load_data_config
from steel_energy.data.holidays_kr import load_holidays
from steel_energy.data.ingest import download_raw
from steel_energy.data.load import build_processed, read_raw_csv, write_processed_parquet
from steel_energy.evaluation.ablation import ablate, write_ablation
from steel_energy.evaluation.baseline_report import (
    PRIMARY_METRIC,
    evaluate_baselines,
    report_meta,
    write_baseline_report,
)
from steel_energy.evaluation.charts import write_charts
from steel_energy.evaluation.classify_report import (
    DEFAULT_VARIANTS,
    DEVIATING_TARGET_F1,
    OVERALL_FLOOR_F1,
    classify_report_meta,
    classify_verdict,
    deviating_f1_across_folds,
    frozen_baseline_deviating_f1,
    frozen_deviating_mask,
    run_classify_ladder,
)
from steel_energy.evaluation.error_analysis import (
    classify_confusions,
    deviating_day_table,
    write_error_analysis,
)
from steel_energy.evaluation.forecast_report import (
    TARGET_MAE,
    forecast_report_meta,
    frozen_baseline_mae,
    ladder_verdict,
    run_ladder,
)
from steel_energy.evaluation.splits import Split, operational_days, select_split
from steel_energy.evaluation.tracking import log_run, sqlite_uri
from steel_energy.features.classify import Variant, build_classify_matrix
from steel_energy.models.schedule import (
    build_schedule_table,
    load_schedule_table,
    write_schedule_table,
)
from steel_energy.models.tuning import tune_lgbm

BASELINE_REPORT_NAME = "baselines_validation.json"

app = typer.Typer(help="Steel Industry Energy: data, training and evaluation commands.")


@app.callback()
def main() -> None:
    """Steel Industry Energy command-line interface."""


@app.command()
def ingest(
    force: bool = False,
    config: Path = Path("configs/data.yaml"),
) -> None:
    """Download the raw dataset, validate it, and write the processed Parquet."""
    cfg = load_data_config(config)
    raw_path = download_raw(cfg, force=force)
    df = build_processed(read_raw_csv(raw_path), expected_rows=cfg.expected_rows)
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.processed_dir / "steel.parquet"
    write_processed_parquet(df, out)
    typer.echo(f"ingested {len(df)} rows -> {out}")


@app.command(name="build-schedule")
def build_schedule(config: Path = Path("configs/data.yaml")) -> None:
    """Regenerate the tariff-period table from the training split alone.

    The table is a committed artifact, so it needs a code path that recreates
    it; `tests/test_schedule.py` asserts the committed file still matches.
    """
    cfg = load_data_config(config)
    processed_path = cfg.processed_dir / "steel.parquet"
    if not processed_path.is_file():
        raise typer.BadParameter(f"{processed_path} is absent; run `steel ingest` first")

    train = select_split(pd.read_parquet(processed_path), Split.TRAIN)
    table = build_schedule_table(train)
    out = write_schedule_table(table, cfg.schedule_path)
    typer.echo(f"built {len(table)} schedule keys from {len(train)} training rows -> {out}")


@app.command()
def evaluate(
    config: Path = Path("configs/data.yaml"),
    freeze: bool = False,
) -> None:
    """Score the M2 baselines on the validation split and log them to MLflow."""
    cfg = load_data_config(config)
    processed_path = cfg.processed_dir / "steel.parquet"
    if not processed_path.is_file():
        raise typer.BadParameter(f"{processed_path} is absent; run `steel ingest` first")

    results = evaluate_baselines(
        pd.read_parquet(processed_path),
        split=Split.VAL,
        holidays_path=cfg.holidays_path,
        schedule_path=cfg.schedule_path,
    )

    tracking_uri = sqlite_uri(cfg.mlflow_db_path)
    for name, metrics in results.items():
        log_run(
            cfg.mlflow_experiment,
            name,
            params={"baseline": name, "split": Split.VAL.value},
            # NaN marks an undefined metric (e.g. no deviating days); MLflow
            # should hold no value at all rather than a meaningless one.
            metrics={k: v for k, v in metrics.items() if math.isfinite(v)},
            tracking_uri=tracking_uri,
            manifest_path=cfg.manifest_path,
        )
        primary = PRIMARY_METRIC[name]
        typer.echo(f"{name:<34} {primary}={metrics[primary]:.6f}")

    meta = report_meta(
        results,
        split=Split.VAL.value,
        schedule_path=cfg.schedule_path,
        manifest_path=cfg.manifest_path,
    )
    typer.echo(f"strongest forecast: {meta['strongest_forecast']}")
    typer.echo(f"strongest classifier: {meta['strongest_classify']}")

    if freeze:
        path = write_baseline_report(results, cfg.reports_dir / BASELINE_REPORT_NAME, meta=meta)
        typer.echo(f"froze {len(results)} baselines -> {path}")


@app.command()
def train(
    task: str = typer.Argument("forecast", help="`forecast` or `classify`"),
    config: Path = Path("configs/data.yaml"),
    tune: bool = False,
    freeze: bool = False,
) -> None:
    """Fit a model ladder on train, score it on validation, report the gate."""
    if task not in {"forecast", "classify"}:
        raise typer.BadParameter(f"unknown task {task!r}; supported: forecast, classify")

    cfg = load_data_config(config)
    processed_path = cfg.processed_dir / "steel.parquet"
    if not processed_path.is_file():
        raise typer.BadParameter(f"{processed_path} is absent; run `steel ingest` first")

    processed = pd.read_parquet(processed_path)
    holidays = set(load_holidays(cfg.holidays_path)["date"])
    schedule_table = load_schedule_table(cfg.schedule_path)

    train_days = operational_days(select_split(processed, Split.TRAIN))
    score_days = operational_days(select_split(processed, Split.VAL))
    tracking_uri = sqlite_uri(cfg.mlflow_db_path)

    if task == "classify":
        _train_classify(
            cfg,
            processed,
            holidays=holidays,
            schedule_table=schedule_table,
            train_days=train_days,
            score_days=score_days,
            tracking_uri=tracking_uri,
            freeze=freeze,
        )
        return

    tuned_params: dict[str, object] | None = None
    if tune:

        def _log_trial(number: int, params: dict[str, object], score: float) -> None:
            log_run(
                cfg.mlflow_experiment,
                f"tune_trial_{number:03d}",
                params={**params, "split": "cv_on_train"},
                metrics={"cv_mae": score},
                tracking_uri=tracking_uri,
                manifest_path=cfg.manifest_path,
            )

        tuned_params, cv_mae = tune_lgbm(
            processed,
            train_days,
            holidays=holidays,
            schedule_table=schedule_table,
            on_trial=_log_trial,
        )
        typer.echo(f"tuned on train CV: mae={cv_mae:.6f} params={tuned_params}")

    scored_frames: dict[str, pd.DataFrame] = {}
    results = run_ladder(
        processed,
        train_days=train_days,
        score_days=score_days,
        holidays=holidays,
        schedule_table=schedule_table,
        tuned_params=tuned_params,
        scored_out=scored_frames,
    )
    verdict = ladder_verdict(results, baseline_mae=frozen_baseline_mae(cfg.reports_dir))

    for name, metrics in results.items():
        log_run(
            cfg.mlflow_experiment,
            name,
            params={"stage": name, "split": Split.VAL.value, "tuned": str(tune)},
            metrics={k: v for k, v in metrics.items() if math.isfinite(v)},
            tracking_uri=tracking_uri,
            manifest_path=cfg.manifest_path,
        )
        typer.echo(f"{name:<24} mae={metrics['mae']:.6f}  [{verdict[name]}]")

    typer.echo(f"best stage: {verdict['best_stage']} mae={verdict['best_mae']}")
    typer.echo(f"gate (MAE <= {TARGET_MAE}): {verdict['gate_met']}")
    typer.echo(f"P10-P90 coverage in 0.75-0.85: {verdict['coverage_in_band']}")

    # design.md makes the error analysis mandatory for every forecast model,
    # so it runs on the best stage every time rather than on request.
    analysis_path = write_error_analysis(
        scored_frames[verdict["best_stage"]],
        cfg.reports_dir / cfg.forecast_error_analysis_name,
        holidays=holidays,
    )
    typer.echo(f"error analysis -> {analysis_path}")

    if freeze:
        for chart in write_charts(cfg.reports_dir):
            typer.echo(f"chart -> {chart}")

    if freeze:
        meta = forecast_report_meta(
            results,
            verdict,
            tuned_params=tuned_params,
            schedule_path=cfg.schedule_path,
            manifest_path=cfg.manifest_path,
        )
        path = write_baseline_report(results, cfg.reports_dir / cfg.forecast_report_name, meta=meta)
        typer.echo(f"froze {len(results)} stages -> {path}")


def _train_classify(
    cfg: object,
    processed: pd.DataFrame,
    *,
    holidays: set[pd.Timestamp],
    schedule_table: pd.DataFrame,
    train_days: pd.DatetimeIndex,
    score_days: pd.DatetimeIndex,
    tracking_uri: str,
    freeze: bool,
) -> None:
    """Task B's ladder: both variants, scored on the frozen deviating subset."""
    config = cast("DataConfig", cfg)
    predictions: dict[str, pd.Series] = {}
    results = run_classify_ladder(
        processed,
        train_days=train_days,
        score_days=score_days,
        holidays=holidays,
        schedule_table=schedule_table,
        predictions_out=predictions,
    )
    baseline = frozen_baseline_deviating_f1(config.reports_dir)
    verdict = classify_verdict(results, baseline=baseline)

    for name, metrics in results.items():
        log_run(
            config.mlflow_experiment,
            name,
            params={"stage": name, "split": Split.VAL.value, "task": "classify"},
            metrics={k: v for k, v in metrics.items() if math.isfinite(v)},
            tracking_uri=tracking_uri,
            manifest_path=config.manifest_path,
        )
        typer.echo(
            f"{name:<22} macro_f1={metrics['macro_f1']:.6f}  "
            f"deviating={metrics['macro_f1_deviating_days']:.6f}  [{verdict[name]}]"
        )

    best = verdict["best_stage"]
    typer.echo(f"best stage: {best} deviating_f1={verdict['best_deviating_f1']}")
    typer.echo(
        f"gate (deviating >= {DEVIATING_TARGET_F1}, overall >= {OVERALL_FLOOR_F1}): "
        f"{verdict['gate_met']}"
    )

    # The validation subset is three days wide, so the same metric is measured
    # again across the training folds before any claim is made about it.
    variant, stage = best.split("_", 1)
    cv_mean, cv_sd = deviating_f1_across_folds(
        processed,
        train_days,
        holidays=holidays,
        schedule_table=schedule_table,
        variant=cast("Variant", variant),
        stage=stage,
    )
    typer.echo(f"cv cross-check ({best}): mean={cv_mean:.6f} sd={cv_sd:.6f}")

    score = processed[processed["operational_day"].isin(score_days)]
    deviating = frozen_deviating_mask(score, schedule_table=schedule_table, holidays=holidays)
    table = deviating_day_table(score, predictions[best], mask=deviating, holidays=holidays)
    typer.echo(f"deviating days scored: {len(table)}")

    # The deviating-day table alone cannot explain this gate: the best stage
    # fixes those days outright, and the floor was missed on the *ordinary*
    # days it overrode. Both sets go in, or the committed analysis explains
    # nothing about the failure it sits beside.
    wrong = pd.Series(predictions[best].to_numpy() != score["Load_Type"].to_numpy())
    wrong.index = score.index
    bad_days = score["operational_day"].isin(score.loc[wrong, "operational_day"].unique())
    errors = deviating_day_table(score, predictions[best], mask=bad_days, holidays=holidays)
    ordinary = errors[~errors["operational_day"].isin(table["operational_day"])]
    typer.echo(f"ordinary days damaged: {len(ordinary)} ({int(ordinary['n_wrong'].sum())} rows)")

    confusions = classify_confusions(
        score["Load_Type"],
        predictions[best],
        operational_day=score["operational_day"],
        mask=deviating,
    )

    if freeze:
        # Both variants: B2 holds only the calendar block, so its electrical row
        # is empty and its calendar row drops everything. B1 is where the
        # contribution of each group is actually visible.
        train = processed[processed["operational_day"].isin(train_days)]
        tables = []
        for ablated in DEFAULT_VARIANTS:
            X_train, y_train = build_classify_matrix(
                train, holidays=holidays, schedule_table=schedule_table, variant=ablated
            )
            X_score, y_score = build_classify_matrix(
                score, holidays=holidays, schedule_table=schedule_table, variant=ablated
            )
            tables.append(ablate(X_train, y_train, X_score, y_score).assign(variant=ablated))
        ablation_path = write_ablation(
            pd.concat(tables, ignore_index=True),
            config.reports_dir / config.classify_ablation_name,
        )
        typer.echo(f"ablation -> {ablation_path}")

        meta = classify_report_meta(
            results,
            verdict,
            schedule_path=config.schedule_path,
            manifest_path=config.manifest_path,
            cv_deviating_f1=(cv_mean, cv_sd),
            cv_stage=best,
        )
        meta["deviating_day_table"] = table.to_json(orient="records", date_format="iso")
        meta["damaged_ordinary_day_table"] = ordinary.to_json(orient="records", date_format="iso")
        meta["confusions_deviating"] = confusions.to_json(orient="records")
        path = write_baseline_report(
            results, config.reports_dir / config.classify_report_name, meta=meta
        )
        typer.echo(f"froze {len(results)} stages -> {path}")
