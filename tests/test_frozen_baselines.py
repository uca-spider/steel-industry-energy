"""Regression guard on the frozen validation baselines.

`reports/baselines_validation.json` is committed so a later milestone cannot
quietly move the bar it has to beat (CLAUDE.md rule #3). The check skips when
the processed Parquet is absent, because ``data/`` is git-ignored: CI checks
the code, and any machine that has ingested the data checks the numbers.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from steel_energy.config import load_data_config
from steel_energy.evaluation.baseline_report import PRIMARY_METRIC, evaluate_baselines

REPORT_PATH = Path("reports/baselines_validation.json")
TOLERANCE = 1e-9


def test_frozen_baselines_match_committed_values() -> None:
    cfg = load_data_config()
    processed_path = cfg.processed_dir / "steel.parquet"
    if not processed_path.is_file():
        pytest.skip(f"{processed_path} is absent; run `steel ingest` to check frozen numbers")
    if not REPORT_PATH.is_file():
        pytest.skip(f"{REPORT_PATH} is absent; run `steel evaluate --freeze` to create it")

    frozen = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    recomputed = evaluate_baselines(
        pd.read_parquet(processed_path),
        holidays_path=cfg.holidays_path,
        schedule_path=cfg.schedule_path,
    )

    assert set(recomputed) == set(frozen)
    for name, metrics in frozen.items():
        metric = PRIMARY_METRIC[name]
        assert recomputed[name][metric] == pytest.approx(metrics[metric], abs=TOLERANCE)
