from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from steel_energy.cli import app
from steel_energy.config import DataConfig
from steel_energy.data.load import build_processed as real_build

runner = CliRunner()

FIXTURE_BYTES = (Path(__file__).parent / "fixtures" / "mini_steel.csv").read_bytes()


def test_cli_help_lists_ingest() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "ingest" in result.output


def test_cli_ingest_writes_processed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_yaml = tmp_path / "data.yaml"
    cfg_yaml.write_text(
        "dataset_id: 851\n"
        "uci_zip_url: https://example.test/uci.zip\n"
        "mirror_url: https://example.test/mirror.csv\n"
        "mirror_sha256: x\n"
        "raw_csv_name: Steel_industry_data.csv\n"
        "expected_rows: 192\n"
        f"raw_dir: {(tmp_path / 'raw').as_posix()}\n"
        f"processed_dir: {(tmp_path / 'processed').as_posix()}\n"
        f"manifest_path: {(tmp_path / 'raw' / 'MANIFEST').as_posix()}\n",
        encoding="utf-8",
    )

    def fake_download(cfg: DataConfig, *, force: bool = False, **_kw: object) -> Path:
        raw = cfg.raw_dir / cfg.raw_csv_name
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_bytes(FIXTURE_BYTES)
        return raw

    monkeypatch.setattr("steel_energy.cli.download_raw", fake_download)
    monkeypatch.setattr(
        "steel_energy.cli.build_processed",
        lambda df, expected_rows=None: real_build(df, None),
    )

    result = runner.invoke(app, ["ingest", "--config", str(cfg_yaml)])

    assert result.exit_code == 0, result.output
    parquets = list((tmp_path / "processed").glob("*.parquet"))
    assert len(parquets) == 1
    assert len(pd.read_parquet(parquets[0])) == 192


def test_cli_evaluate_rejects_missing_processed_data(tmp_path: Path) -> None:
    cfg_yaml = tmp_path / "data.yaml"
    cfg_yaml.write_text(
        "dataset_id: 851\n"
        "uci_zip_url: https://example.test/uci.zip\n"
        "mirror_url: https://example.test/mirror.csv\n"
        "mirror_sha256: x\n"
        "raw_csv_name: Steel_industry_data.csv\n"
        "expected_rows: 192\n"
        f"raw_dir: {(tmp_path / 'raw').as_posix()}\n"
        f"processed_dir: {(tmp_path / 'processed').as_posix()}\n"
        f"manifest_path: {(tmp_path / 'raw' / 'MANIFEST').as_posix()}\n",
        encoding="utf-8",
    )

    result = runner.invoke(app, ["evaluate", "--config", str(cfg_yaml)])

    assert result.exit_code != 0
    assert "steel ingest" in result.output


def _minimal_config_yaml(tmp_path: Path) -> Path:
    cfg_yaml = tmp_path / "data.yaml"
    cfg_yaml.write_text(
        "dataset_id: 851\n"
        "uci_zip_url: https://example.test/uci.zip\n"
        "mirror_url: https://example.test/mirror.csv\n"
        "mirror_sha256: x\n"
        "raw_csv_name: Steel_industry_data.csv\n"
        "expected_rows: 192\n"
        f"raw_dir: {(tmp_path / 'raw').as_posix()}\n"
        f"processed_dir: {(tmp_path / 'processed').as_posix()}\n"
        f"manifest_path: {(tmp_path / 'raw' / 'MANIFEST').as_posix()}\n",
        encoding="utf-8",
    )
    return cfg_yaml


def test_train_rejects_an_unknown_task(tmp_path: Path) -> None:
    result = runner.invoke(
        app, ["train", "nowcast", "--config", str(_minimal_config_yaml(tmp_path))]
    )

    assert result.exit_code != 0
    assert "forecast" in result.output


def test_train_classify_is_a_supported_task(tmp_path: Path) -> None:
    """It must fail on the absent parquet, not on the task name."""
    result = runner.invoke(
        app, ["train", "classify", "--config", str(_minimal_config_yaml(tmp_path))]
    )

    assert result.exit_code != 0
    assert "steel ingest" in result.output
    assert "unknown task" not in result.output


def test_train_rejects_missing_processed_data(tmp_path: Path) -> None:
    result = runner.invoke(
        app, ["train", "forecast", "--config", str(_minimal_config_yaml(tmp_path))]
    )

    assert result.exit_code != 0
    assert "steel ingest" in result.output
