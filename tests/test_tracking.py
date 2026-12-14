"""MLflow run logging.

``tracking_uri`` always points at a SQLite file under ``tmp_path`` so no test
ever writes into the project's real tracking store.
"""

import json
from pathlib import Path

import mlflow

from steel_energy.evaluation.tracking import (
    git_commit,
    log_run,
    raw_data_sha256,
    sqlite_uri,
)


def test_log_run_records_params_metrics_and_tags(tmp_path: Path) -> None:
    manifest = tmp_path / "MANIFEST"
    manifest.write_text(json.dumps({"name": "x.csv", "sha256": "abc123"}), encoding="utf-8")
    uri = sqlite_uri(tmp_path / "mlflow.db")

    run_id = log_run(
        "steel-test",
        "baseline-yesterday",
        params={"baseline": "yesterday", "split": "val"},
        metrics={"mae": 1.25},
        tracking_uri=uri,
        manifest_path=manifest,
    )

    mlflow.set_tracking_uri(uri)
    run = mlflow.tracking.MlflowClient(tracking_uri=uri).get_run(run_id)
    assert run.data.params["baseline"] == "yesterday"
    assert run.data.metrics["mae"] == 1.25
    assert run.data.tags["seed"] == "42"
    assert run.data.tags["git_commit"] == git_commit()
    assert run.data.tags["data_sha256"] == "abc123"


def test_raw_data_sha256_returns_none_when_manifest_missing(tmp_path: Path) -> None:
    assert raw_data_sha256(tmp_path / "nope" / "MANIFEST") is None


def test_sqlite_uri_uses_forward_slashes(tmp_path: Path) -> None:
    uri = sqlite_uri(tmp_path / "mlflow.db")

    assert uri.startswith("sqlite:///")
    assert "\\" not in uri
