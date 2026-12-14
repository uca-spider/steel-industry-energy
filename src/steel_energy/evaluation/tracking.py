"""MLflow run logging.

Every experiment run records the three things that make it reproducible:
the seed, the git commit of the code, and the SHA-256 of the raw data it was
built from (CLAUDE.md, "Cara kerja").
"""

import json
import subprocess
from pathlib import Path

import mlflow

DEFAULT_SEED = 42
UNKNOWN = "unknown"


def sqlite_uri(db_path: Path) -> str:
    """Tracking URI for a local SQLite store at ``db_path``.

    MLflow has retired the filesystem store (``./mlruns``), so the local store
    is a single SQLite file. ``mlflow ui`` needs the same URI passed as
    ``--backend-store-uri``.
    """
    path = Path(db_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    return "sqlite:///" + path.as_posix()


def git_commit() -> str:
    """Short SHA of HEAD, or ``"unknown"`` outside a git repository."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return UNKNOWN
    return completed.stdout.strip() or UNKNOWN


def raw_data_sha256(manifest_path: Path) -> str | None:
    """The ``sha256`` recorded in ``data/raw/MANIFEST``, or None when absent."""
    path = Path(manifest_path)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    recorded = payload.get("sha256")
    return str(recorded) if recorded else None


def log_run(
    experiment: str,
    run_name: str,
    *,
    params: dict[str, object],
    metrics: dict[str, float],
    tracking_uri: str,
    manifest_path: Path,
    seed: int = DEFAULT_SEED,
) -> str:
    """Log one run under ``experiment`` and return its run id."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(
            {
                "seed": str(seed),
                "git_commit": git_commit(),
                "data_sha256": raw_data_sha256(manifest_path) or UNKNOWN,
            }
        )
        mlflow.log_params({key: str(value) for key, value in params.items()})
        mlflow.log_metrics(metrics)
        return str(run.info.run_id)
