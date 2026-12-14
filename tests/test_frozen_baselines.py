"""Regression guard on the frozen validation baselines.

`reports/baselines_validation.json` is committed so a later milestone cannot
quietly move the bar it has to beat (CLAUDE.md rule #3). The check skips when
the processed Parquet is absent, because ``data/`` is git-ignored: CI checks
the code, and any machine that has ingested the data checks the numbers.
"""

import json
import math
from pathlib import Path

import pandas as pd
import pytest

from steel_energy.config import load_data_config
from steel_energy.evaluation.baseline_report import (
    DEVIATING_MASK_SOURCE,
    META_KEY,
    evaluate_baselines,
)

REPORT_PATH = Path("reports/baselines_validation.json")
TOLERANCE = 1e-9


def test_frozen_baselines_match_committed_values() -> None:
    cfg = load_data_config()
    processed_path = cfg.processed_dir / "steel.parquet"
    if not processed_path.is_file():
        pytest.skip(f"{processed_path} is absent; run `steel ingest` to check frozen numbers")
    # A missing report is a failure, not a skip: deleting the frozen record
    # must not silently disable the guard that protects it.
    assert REPORT_PATH.is_file(), f"{REPORT_PATH} is missing; it is a committed artifact"

    frozen = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    meta = frozen.pop(META_KEY)
    recomputed = evaluate_baselines(
        pd.read_parquet(processed_path),
        holidays_path=cfg.holidays_path,
        schedule_path=cfg.schedule_path,
    )

    assert set(recomputed) == set(frozen)
    assert meta["strongest_forecast"] in recomputed
    assert meta["strongest_classify"] in recomputed
    assert meta["deviating_mask_from"] == DEVIATING_MASK_SOURCE

    for name, metrics in frozen.items():
        for metric, frozen_value in metrics.items():
            if frozen_value is None:  # an undefined metric, written as null
                assert not math.isfinite(recomputed[name][metric])
                continue
            assert recomputed[name][metric] == pytest.approx(frozen_value, abs=TOLERANCE), (
                f"{name}.{metric} moved"
            )
