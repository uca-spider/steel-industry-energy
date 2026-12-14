from pathlib import Path

from steel_energy.config import DataConfig, load_data_config


def test_load_data_config_reads_yaml(tmp_path: Path) -> None:
    yaml_text = """
dataset_id: 851
uci_zip_url: https://example.test/851.zip
mirror_url: https://example.test/mirror.csv
mirror_sha256: 22b56aec08df4d0d2a4e18203e86c680b414c7aa46b3bbde5030e9db625f51cb
raw_csv_name: Steel_industry_data.csv
expected_rows: 35040
raw_dir: data/raw
processed_dir: data/processed
manifest_path: data/raw/MANIFEST
"""
    cfg_path = tmp_path / "data.yaml"
    cfg_path.write_text(yaml_text, encoding="utf-8")

    cfg = load_data_config(cfg_path)

    assert isinstance(cfg, DataConfig)
    assert cfg.dataset_id == 851
    assert cfg.expected_rows == 35040
    assert cfg.mirror_sha256 == "22b56aec08df4d0d2a4e18203e86c680b414c7aa46b3bbde5030e9db625f51cb"
    assert cfg.raw_dir == Path("data/raw")
    assert cfg.manifest_path == Path("data/raw/MANIFEST")


def test_config_exposes_external_paths() -> None:
    cfg = load_data_config()

    assert cfg.holidays_path == Path("data/external/kr_holidays_2018.csv")
    assert cfg.schedule_path == Path("data/external/tariff_periods.csv")
    assert isinstance(cfg.mlflow_db_path, Path)
