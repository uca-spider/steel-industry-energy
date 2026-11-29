# Rencana M0 — Kerangka Repo

29 Nov 2026 · Status: rencana, menunggu aba-aba "mulai M0" · Sumber kebenaran desain: `docs/design.md`

> **Catatan bahasa.** Keputusan 29 Nov 2026: bahasa kode, README, dan commit = **Inggris**; identifier tetap
> Inggris. Dokumen rencana ini sendiri ditulis Indonesia agar konsisten dengan `design.md`/`CLAUDE.md`, tetapi
> **semua file repo yang dihasilkan** (README, komentar/docstring, nama step CI, pesan commit) ditulis Inggris.

## 1. Tujuan & gate M0

M0 hanya membangun **kerangka repo yang hijau**: struktur folder, manajemen dependensi `uv` + lockfile,
tooling kualitas (ruff/mypy/pre-commit), dan CI yang lolos. Belum ada logika domain.

- **Gate (dari `design.md`):** `make check` lolos di CI (lint + type check + tes) pada repo bersih.
- **Bukti yang akan ditunjukkan:** output `make check` lokal yang hijau + tautan run GitHub Actions hijau,
  lalu berhenti dan minta persetujuan sebelum M1.

**Keputusan yang memengaruhi M0:**

- Deep learning **dicoret** → tidak ada `darts`/torch di dependensi.
- Hosting gratis **masuk scope**, tetapi serving (API/dashboard/Docker) baru di **M6** → di M0 belum ada
  Dockerfile/`app`/`serving` berisi kode. Folder disiapkan sebagai placeholder saja.
- Horizon day-ahead per 15 menit & bahasa Inggris tidak mengubah isi M0 selain teks README.

## 2. Keputusan kecil yang perlu konfirmasi sebelum eksekusi

Tiga hal ini tidak ada di `design.md`. Default saya di bawah; koreksi kalau tidak setuju.

1. **Lisensi:** usul **MIT** (lazim untuk portofolio, permisif). Tulis `LICENSE` + `license` di `pyproject.toml`.
2. **Strategi dependensi:** usul **semua runtime deps dideklarasikan sekarang** di `[project.dependencies]`
   (lockfile stabil sejak awal), tooling di `[dependency-groups] dev`. Alternatif: pisah per-milestone pakai
   optional-extras agar M0 ringan. Saya pilih yang pertama karena lebih reproducible dan minim churn lockfile.
3. **mypy di pre-commit:** usul dijalankan sebagai *local hook* lewat `uv run` supaya `pre-commit` dan
   `make check` memberi hasil sama. Kalau terasa lambat, mypy bisa dipindah ke CI saja.

## 3. Daftar file yang dibuat di M0

```text
steel-energy/
├── .github/
│   └── workflows/
│       └── ci.yml                  # lint + type check + test via uv (ubuntu, py3.11)
├── .gitignore                      # abaikan data mentah/olahan, mlruns, cache, venv
├── .pre-commit-config.yaml         # ruff (lint+format), hygiene hooks, mypy (local)
├── .python-version                 # 3.11
├── LICENSE                         # MIT (lihat §2)
├── Makefile                        # install, lint, format, typecheck, test, check, clean
├── README.md                       # skeleton berbahasa Inggris (lihat §8)
├── pyproject.toml                  # metadata, deps, konfigurasi ruff & mypy & pytest
├── uv.lock                         # hasil `uv lock`, di-commit
├── configs/
│   └── .gitkeep                    # data.yaml dst. menyusul di M1/M2
├── data/
│   ├── raw/.gitkeep                # diisi hanya oleh `steel ingest` (M1)
│   ├── external/.gitkeep
│   └── processed/.gitkeep
├── reports/.gitkeep
├── app/.gitkeep                    # dashboard Streamlit menyusul (M6)
├── src/
│   └── steel_energy/
│       ├── __init__.py             # __version__ = "0.0.0"
│       ├── py.typed                # tandai paket ber-type hint (PEP 561)
│       ├── data/__init__.py        # paket kosong (modul isi menyusul M1)
│       ├── features/__init__.py    # (M3)
│       ├── models/__init__.py      # (M3/M4)
│       ├── evaluation/__init__.py  # (M2)
│       └── serving/__init__.py     # (M6)
└── tests/
    ├── __init__.py
    └── test_smoke.py               # impor paket + cek __version__, agar pytest hijau
```

Sudah ada dan **tidak** disentuh di M0: `docs/` (design, findings, plan ini), `notebooks/00_prototype.ipynb`.
Folder `notebooks/` cukup ditambah `.gitkeep` kalau perlu; notebook EDA/error-analysis baru di M1+.

Catatan: modul yang disebut di tree `design.md` (`ingest.py`, `schema.py`, `calendar.py`, `build.py`,
`baselines.py`, `cli.py`, dst.) **belum** dibuat di M0 — dibuat pada milestone pemiliknya. M0 hanya menyiapkan
paket (direktori + `__init__.py`) supaya struktur timport sudah benar.

## 4. Isi `pyproject.toml`

Build backend ringan (`hatchling`), layout `src/`. Versi di bawah adalah **lower bound**; `uv.lock` yang
mengunci versi persis. Semua paket ada di tech stack `design.md` (tidak ada tambahan di luar stack).

```toml
[project]
name = "steel-energy"
version = "0.0.0"
description = "Day-ahead electricity-consumption forecasting and Load_Type classification for the DAEWOO Steel 2018 dataset."
readme = "README.md"
requires-python = ">=3.11,<3.12"
license = { text = "MIT" }
authors = [{ name = "..." }]           # diisi saat eksekusi

dependencies = [
  # data & validation
  "pandas>=2.2",
  "pyarrow>=17.0",                      # parquet di data/processed
  "pandera[pandas]>=0.22",
  "numpy>=1.26",
  # config
  "pydantic>=2.7",
  "pydantic-settings>=2.4",
  "pyyaml>=6.0",
  # models & tuning & tracking & interpretation
  "scikit-learn>=1.5",
  "lightgbm>=4.5",
  "optuna>=4.0",
  "mlflow>=2.17",
  "shap>=0.46",
  "matplotlib>=3.9",                    # plot error/profil di reports
  # data sources
  "ucimlrepo>=0.0.7",
  "holidays>=0.58",
  # CLI & serving (dipakai M6; dideklarasikan sekarang agar lockfile stabil)
  "typer>=0.12",
  "fastapi>=0.115",
  "uvicorn[standard]>=0.32",
  "streamlit>=1.39",
]

[project.scripts]
steel = "steel_energy.cli:app"          # entry point; modul cli.py menyusul (M1+)

[dependency-groups]
dev = [
  "ruff>=0.7",
  "mypy>=1.13",
  "pytest>=8.3",
  "pytest-cov>=5.0",
  "pre-commit>=4.0",
  "pandas-stubs>=2.2",
  "types-pyyaml>=6.0",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/steel_energy"]

# ---- ruff ----
[tool.ruff]
line-length = 100
target-version = "py311"
src = ["src", "tests"]

[tool.ruff.lint]
select = ["E", "F", "I", "UP", "B", "SIM", "C4", "RUF"]
# aturan antibocor & lainnya ditegakkan lewat tes, bukan linter

[tool.ruff.lint.isort]
known-first-party = ["steel_energy"]

# ---- mypy ----
[tool.mypy]
python_version = "3.11"
packages = ["steel_energy", "tests"]
strict = true
warn_unused_configs = true
# pustaka tanpa stub resmi: jangan gagalkan type check karena ini
[[tool.mypy.overrides]]
module = ["lightgbm.*", "shap.*", "mlflow.*", "optuna.*", "ucimlrepo.*", "streamlit.*", "sklearn.*"]
ignore_missing_imports = true

# ---- pytest ----
[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q"
```

> Catatan: `[project.scripts] steel = ...` menunjuk ke `cli.py` yang belum ada. Entry point boleh dideklarasikan
> lebih dulu; `uv run steel ...` baru berfungsi setelah `cli.py` dibuat (M1). Kalau lebih suka bersih, baris ini
> bisa ditunda ke M1 — saya condong menundanya agar M0 tidak menyebut modul yang belum ada. **Konfirmasi.**

## 5. Target `Makefile`

Ditujukan untuk CI (Ubuntu) dan dev. Di Windows jalankan lewat Git Bash, atau panggil langsung `uv run ...`.

```make
.DEFAULT_GOAL := check

install:            ## sync environment dari lockfile
	uv sync --frozen

lint:               ## ruff lint + format check (tanpa mengubah file)
	uv run ruff check .
	uv run ruff format --check .

format:             ## perbaiki lint yang bisa otomatis + format
	uv run ruff check --fix .
	uv run ruff format .

typecheck:          ## mypy
	uv run mypy

test:               ## pytest
	uv run pytest

check: lint typecheck test   ## gate M0

clean:              ## hapus cache
	rm -rf .pytest_cache .mypy_cache .ruff_cache **/__pycache__

.PHONY: install lint format typecheck test check clean
```

Target `ingest`/`train`/`evaluate`/`mlflow-ui`/`app` (yang disebut di `CLAUDE.md` sebagai "target setelah M0")
ditambahkan pada milestone pemiliknya, bukan di M0.

## 6. Konfigurasi ruff / mypy / pre-commit

- **ruff & mypy:** dikonfigurasi di `pyproject.toml` (lihat §4), jadi satu sumber kebenaran. ruff dipakai
  untuk lint **dan** format (pengganti black). mypy `strict` dengan override `ignore_missing_imports` untuk
  pustaka tanpa stub.
- **`.pre-commit-config.yaml`:**

```yaml
repos:
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.7.4                 # samakan dengan floor di pyproject saat eksekusi
    hooks:
      - id: ruff                # lint
        args: [--fix]
      - id: ruff-format         # format
  - repo: https://github.com/pre-commit/pre-commit-hooks
    rev: v5.0.0
    hooks:
      - id: end-of-file-fixer
      - id: trailing-whitespace
      - id: check-yaml
      - id: check-toml
      - id: check-added-large-files
        args: [--maxkb=512]     # cegah data mentah ter-commit tak sengaja
      - id: check-merge-conflict
  - repo: local
    hooks:
      - id: mypy
        name: mypy
        entry: uv run mypy
        language: system
        types: [python]
        pass_filenames: false
```

## 7. Workflow GitHub Actions (`.github/workflows/ci.yml`)

Satu job: setup `uv`, pasang Python 3.11, sync dari lockfile (`--frozen`), jalankan `make check`.

```yaml
name: CI
on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  check:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Install uv
        uses: astral-sh/setup-uv@v3
        with:
          enable-cache: true
      - name: Install Python
        run: uv python install 3.11
      - name: Sync dependencies
        run: uv sync --frozen
      - name: Run checks
        run: make check
```

Catatan: "smoke training pada sampel kecil" yang disebut `design.md` butuh kode training (M3+), jadi
ditambahkan sebagai step/job CI terpisah pada milestone itu. Di M0 CI hanya `make check`.

## 8. Placeholder minimal agar `make check` hijau

pytest keluar dengan kode 5 kalau tidak ada tes terkumpul, jadi butuh minimal satu tes nyata.

- `src/steel_energy/__init__.py`:
  ```python
  """Steel Industry Energy: forecasting and Load_Type classification."""

  __version__ = "0.0.0"
  ```
- `src/steel_energy/py.typed` — file kosong.
- `tests/test_smoke.py`:
  ```python
  import steel_energy


  def test_version_is_exposed() -> None:
      assert steel_energy.__version__ == "0.0.0"
  ```
- `README.md` (skeleton, Inggris): judul, satu paragraf ringkas, badge CI, blok Quickstart
  (`uv sync`, `make check`) dengan catatan "work in progress — M0", sitasi dataset, dan baris lisensi.
  Tabel hasil otomatis dari MLflow menyusul di M7.

## 9. `.gitignore` (poin penting)

```gitignore
# python
__pycache__/
*.py[cod]
.venv/
# tooling caches
.pytest_cache/
.mypy_cache/
.ruff_cache/
# experiment tracking & outputs
mlruns/
reports/final/
# data: jangan commit isi mentah/olahan, tapi simpan struktur folder & manifest
data/raw/*
!data/raw/.gitkeep
!data/raw/MANIFEST
data/processed/*
!data/processed/.gitkeep
data/external/*
!data/external/.gitkeep
```

## 10. Urutan eksekusi & commit (Conventional Commits, Inggris)

Tetap commit kecil. Usulan:

1. `chore: scaffold repo structure and tooling config` — `pyproject.toml`, `.python-version`, `.gitignore`,
   `LICENSE`, folder + `.gitkeep`/`__init__.py`, `src/steel_energy/__init__.py`, `py.typed`, `tests/test_smoke.py`.
2. `chore: add uv lockfile` — hasil `uv lock` (`uv.lock`).
3. `build: add Makefile and pre-commit config`.
4. `ci: add GitHub Actions check workflow`.
5. `docs: add M0 README skeleton`.

Setiap pesan commit diakhiri baris atribusi `Co-Authored-By` sesuai aturan sesi.

## 11. Yang TIDAK dilakukan di M0 (ditunda)

- Logika domain apa pun: ingest, skema pandera, fitur, baseline, model, evaluasi, CLI, API, dashboard.
- Dockerfile / docker-compose (M6).
- Smoke-training di CI (M3+).
- Penanganan timestamp 00:00 & tesnya (M1) — sudah dicatat sebagai utang, dikunci di M1.

## 12. Definition of Done M0

- [ ] Struktur folder & file di §3 ada.
- [ ] `uv sync --frozen` berjalan dari `uv.lock` yang di-commit.
- [ ] `make check` (lint + mypy + pytest) hijau secara lokal — lampirkan output.
- [ ] `pre-commit run --all-files` hijau.
- [ ] GitHub Actions `CI` hijau di push pertama — lampirkan tautan run.
- [ ] Berhenti, tunjukkan bukti, minta persetujuan sebelum M1.
