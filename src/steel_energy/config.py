"""Typed configuration for the data layer, loaded from YAML."""

from pathlib import Path

import yaml
from pydantic import BaseModel


class DataConfig(BaseModel):
    """Source, hashing and path configuration for ``steel ingest``."""

    dataset_id: int
    uci_zip_url: str
    mirror_url: str
    mirror_sha256: str
    raw_csv_name: str
    expected_rows: int
    raw_dir: Path
    processed_dir: Path
    manifest_path: Path

    # Versioned calendar files, committed under data/external/.
    holidays_path: Path = Path("data/external/kr_holidays_2018.csv")
    schedule_path: Path = Path("data/external/tariff_periods.csv")

    # Experiment tracking. MLflow has retired the ./mlruns file store, so the
    # local store is a SQLite file; `mlflow ui` needs it as --backend-store-uri.
    mlflow_db_path: Path = Path("mlruns.db")
    mlflow_experiment: str = "steel-energy"
    reports_dir: Path = Path("reports")
    forecast_report_name: str = "forecast_validation.json"
    forecast_error_analysis_name: str = "forecast_error_analysis.json"
    classify_report_name: str = "classify_validation.json"
    classify_ablation_name: str = "classify_ablation.json"


def load_data_config(path: Path = Path("configs/data.yaml")) -> DataConfig:
    """Read ``path`` as YAML and validate it into a :class:`DataConfig`."""
    with Path(path).open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return DataConfig(**raw)
