"""Download the raw dataset, hash it, and record a manifest.

Primary source is the UCI static zip (raw CSV bytes); the mirror is a fallback
accepted only when its SHA-256 matches the configured hash. The CSV bytes are
written to ``raw_dir`` and their SHA-256 recorded in the manifest, so raw data
is reproducible and never silently changed (CLAUDE.md rule #4).
"""

import hashlib
import io
import json
import urllib.request
import zipfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from steel_energy.config import DataConfig

Fetcher = Callable[[str], bytes]


def sha256_file(path: Path) -> str:
    """SHA-256 hex digest of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_manifest(path: Path, *, name: str, sha256: str, source: str) -> None:
    """Write the raw-data manifest as JSON."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(
            {
                "name": name,
                "sha256": sha256,
                "source": source,
                "downloaded_at": datetime.now(UTC).isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _fetch_url(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "steel-energy-ingest"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return bytes(response.read())


def _fetch_uci_zip(url: str) -> bytes:
    raw = _fetch_url(url)
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        csv_names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError("no CSV found in the UCI zip")
        return archive.read(csv_names[0])


def _obtain(cfg: DataConfig, uci_fetch: Fetcher, mirror_fetch: Fetcher) -> tuple[bytes, str]:
    try:
        return uci_fetch(cfg.uci_zip_url), "uci"
    except Exception:
        data = mirror_fetch(cfg.mirror_url)
        if hashlib.sha256(data).hexdigest() != cfg.mirror_sha256:
            raise ValueError("mirror SHA-256 does not match the configured hash") from None
        return data, "mirror"


def _manifest_sha(path: Path) -> str | None:
    if not Path(path).exists():
        return None
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    sha = manifest.get("sha256")
    return str(sha) if sha is not None else None


def download_raw(
    cfg: DataConfig,
    *,
    force: bool = False,
    uci_fetch: Fetcher | None = None,
    mirror_fetch: Fetcher | None = None,
) -> Path:
    """Ensure the raw CSV exists under ``cfg.raw_dir`` and return its path.

    If the file already exists and matches the manifest hash, it is returned
    unchanged unless ``force`` is set. Otherwise the bytes are fetched (UCI
    first, hash-checked mirror as fallback), written, and the manifest updated.
    """
    uci_fetch = uci_fetch or _fetch_uci_zip
    mirror_fetch = mirror_fetch or _fetch_url
    raw_path = cfg.raw_dir / cfg.raw_csv_name

    if raw_path.exists() and not force:
        recorded = _manifest_sha(cfg.manifest_path)
        if recorded is not None and recorded == sha256_file(raw_path):
            return raw_path

    data, source = _obtain(cfg, uci_fetch, mirror_fetch)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_bytes(data)
    write_manifest(
        cfg.manifest_path,
        name=cfg.raw_csv_name,
        sha256=hashlib.sha256(data).hexdigest(),
        source=source,
    )
    return raw_path
