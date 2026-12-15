"""Command-line interface for steel-energy."""

import math
from pathlib import Path

import pandas as pd
import typer

from steel_energy.config import load_data_config
from steel_energy.data.holidays_kr import load_holidays
from steel_energy.data.ingest import download_raw
from steel_energy.data.load import build_processed, read_raw_csv, write_processed_parquet
from steel_energy.evaluation.baseline_report import (
    PRIMARY_METRIC,
    evaluate_baselines,
    report_meta,
    write_baseline_report,
)
from steel_energy.evaluation.charts import write_charts
from steel_energy.evaluation.error_analysis import write_error_analysis
from steel_energy.evaluation.forecast_report import (
    TARGET_MAE,
    forecast_report_meta,
    frozen_baseline_mae,
    ladder_verdict,
    run_ladder,
)
from steel_energy.evaluation.splits import Split, operational_days, select_split
from steel_energy.evaluation.tracking import log_run, sqlite_uri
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
    task: str = typer.Argument("forecast", help="only `forecast` exists; classify is M4"),
    config: Path = Path("configs/data.yaml"),
    tune: bool = False,
    freeze: bool = False,
) -> None:
    """Fit the forecast ladder on train, score it on validation, report the gate."""
    if task != "forecast":
        raise typer.BadParameter(f"unknown task {task!r}; supported: forecast")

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
