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


def load_data_config(path: Path = Path("configs/data.yaml")) -> DataConfig:
    """Read ``path`` as YAML and validate it into a :class:`DataConfig`."""
    with Path(path).open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return DataConfig(**raw)
