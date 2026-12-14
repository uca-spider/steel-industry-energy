import hashlib
import json
from pathlib import Path

import pytest

from steel_energy.config import DataConfig
from steel_energy.data.ingest import download_raw, sha256_file

FIXTURE = Path(__file__).parent / "fixtures" / "mini_steel.csv"
FIXTURE_BYTES = FIXTURE.read_bytes()
FIXTURE_SHA = hashlib.sha256(FIXTURE_BYTES).hexdigest()


def _config(tmp_path: Path, mirror_sha: str = "deadbeef") -> DataConfig:
    return DataConfig(
        dataset_id=851,
        uci_zip_url="https://example.test/uci.zip",
        mirror_url="https://example.test/mirror.csv",
        mirror_sha256=mirror_sha,
        raw_csv_name="Steel_industry_data.csv",
        expected_rows=35040,
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        manifest_path=tmp_path / "raw" / "MANIFEST",
    )


def test_download_writes_file_and_manifest(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    path = download_raw(cfg, uci_fetch=lambda _url: FIXTURE_BYTES)
    assert path.read_bytes() == FIXTURE_BYTES
    assert sha256_file(path) == FIXTURE_SHA
    manifest = json.loads(cfg.manifest_path.read_text())
    assert manifest["sha256"] == FIXTURE_SHA
    assert manifest["source"] == "uci"


def _raise(_url: str) -> bytes:
    raise RuntimeError("uci unavailable")


def test_mirror_rejected_on_hash_mismatch(tmp_path: Path) -> None:
    cfg = _config(tmp_path, mirror_sha="0" * 64)
    with pytest.raises(ValueError):
        download_raw(cfg, uci_fetch=_raise, mirror_fetch=lambda _url: FIXTURE_BYTES)
    assert not (cfg.raw_dir / cfg.raw_csv_name).exists()


def test_mirror_accepted_on_hash_match(tmp_path: Path) -> None:
    cfg = _config(tmp_path, mirror_sha=FIXTURE_SHA)
    path = download_raw(cfg, uci_fetch=_raise, mirror_fetch=lambda _url: FIXTURE_BYTES)
    assert path.read_bytes() == FIXTURE_BYTES
    manifest = json.loads(cfg.manifest_path.read_text())
    assert manifest["source"] == "mirror"


def test_rerun_is_idempotent(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    download_raw(cfg, uci_fetch=lambda _url: FIXTURE_BYTES)
    # second run must not fetch
    path = download_raw(cfg, uci_fetch=_raise, mirror_fetch=_raise)
    assert path.read_bytes() == FIXTURE_BYTES
    # with force it fetches again
    forced = download_raw(cfg, force=True, uci_fetch=lambda _url: FIXTURE_BYTES)
    assert forced.read_bytes() == FIXTURE_BYTES


@pytest.mark.integration
def test_integration_real_download(tmp_path: Path) -> None:
    from steel_energy.config import load_data_config
    from steel_energy.data.load import build_processed, read_raw_csv

    base = load_data_config()
    cfg = base.model_copy(
        update={
            "raw_dir": tmp_path / "raw",
            "processed_dir": tmp_path / "processed",
            "manifest_path": tmp_path / "raw" / "MANIFEST",
        }
    )
    try:
        path = download_raw(cfg)
    except OSError as exc:  # URLError is an OSError subclass
        pytest.skip(f"network unavailable: {exc}")
    df = build_processed(read_raw_csv(path), expected_rows=cfg.expected_rows)
    assert len(df) == 35040
