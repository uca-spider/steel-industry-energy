# M1 — Data Layer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (native) or superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the data layer — reproducible ingest of the UCI dataset with a SHA-256 manifest, the end-of-interval timestamp correction (locked by tests), pandera schema validation, and a validated Parquet output — all driven by a `steel ingest` CLI command.

**Architecture:** A `steel ingest` Typer command runs a one-way pipeline: download the raw CSV bytes (UCI primary, hash-checked mirror fallback) → write to `data/raw/` + record SHA-256 in `data/raw/MANIFEST` → read with the correct encoding/date format → correct the 00:00 "end-of-interval" rows and derive operational day + slot → validate with pandera → write Parquet to `data/processed/`. Pure logic (timestamp correction, schema) is isolated so it is unit-testable offline on a small committed fixture; the real network download is exercised by one integration test that skips when offline.

**Tech Stack:** Python 3.11, pandas, pandera, pyarrow (Parquet), pydantic + PyYAML (config), Typer (CLI), hashlib/zipfile/urllib (ingest). All already in `uv.lock`.

**Spec:** `docs/design.md` (Kontrak data, Desain evaluasi) and `CLAUDE.md` (Data section: timestamp convention; rule #4 raw immutability). This plan argues from those; executors read both.

## Global Constraints

- Language of code comments/docstrings, README, commits: **English**. Identifiers always English. (decision 29 Nov 2026)
- No new dependencies beyond the `docs/design.md` tech stack without asking.
- Raw data is never mutated: `data/raw/` is written only by `steel ingest`, guarded by SHA-256 in `data/raw/MANIFEST` (CLAUDE.md rule #4). `data/raw/` stays git-ignored.
- CSV encoding: `utf-8-sig` (BOM). Raw date format: `%d/%m/%Y %H:%M`.
- Timestamp convention (CLAUDE.md): timestamp = **end** of a 15-min interval. A `00:00` row is dated the written day but is really `24:00` of that day → shift **+1 day**. Corrected range: `2018-01-01 00:15` … `2019-01-01 00:00`. Operational day = `date(timestamp − 15min)`; slot = `0..95` from interval start. Never sort by the raw date string (the prototype bug).
- Dataset facts: **35,040** rows; 11 columns; `Load_Type ∈ {Light_Load, Medium_Load, Maximum_Load}`; `WeekStatus ∈ {Weekday, Weekend}`.
- Exact column names: `date`, `Usage_kWh`, `Lagging_Current_Reactive.Power_kVarh`, `Leading_Current_Reactive_Power_kVarh`, `CO2(tCO2)`, `Lagging_Current_Power_Factor`, `Leading_Current_Power_Factor`, `NSM`, `WeekStatus`, `Day_of_week`, `Load_Type`.
- Mirror (fallback only): `https://raw.githubusercontent.com/Hokfu/Energy-Consumption-Model/main/Steel_industry_data.csv`, SHA-256 `22b56aec08df4d0d2a4e18203e86c680b414c7aa46b3bbde5030e9db625f51cb`. Accepted only if its hash matches; if UCI and mirror differ, UCI wins.
- Seed 42 where randomness ever appears (none expected in M1).

## Review Focus

Input classes the spec implies but no happy-path test exercises; each has a test attached to the owning task.

1. **Year-boundary 00:00 row** — `31/12/2018 00:00` must shift to `2019-01-01 00:00`, not stay in 2018. (Task 2)
2. **Mirror hash mismatch** — if the mirror bytes' SHA-256 ≠ the configured hash, ingest must refuse them (not silently accept a changed mirror). (Task 5)
3. **BOM / encoding** — reading without `utf-8-sig` corrupts the first column name (`﻿date`); the reader must strip the BOM. (Task 4)
4. **Idempotent re-run** — running `ingest` when `data/raw/` already holds the file with the manifest hash must not re-download or mutate it unless `--force`. (Task 5)
5. **NSM / calendar inconsistency** — a row whose `NSM`, `Day_of_week`, or `WeekStatus` disagrees with its (corrected) timestamp must fail validation, catching a mis-parsed or mis-shifted frame. (Task 3)

---

### Task 1: Data config loader

**Files:**
- Create: `configs/data.yaml`
- Create: `src/steel_energy/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `DataConfig` (pydantic model) with fields `dataset_id: int`, `uci_zip_url: str`, `mirror_url: str`, `mirror_sha256: str`, `raw_csv_name: str`, `expected_rows: int`, `raw_dir: Path`, `processed_dir: Path`, `manifest_path: Path`; and `load_data_config(path: Path = Path("configs/data.yaml")) -> DataConfig`.

- [ ] **Step 1: Write the failing test** in `tests/test_config.py`: `test_load_data_config_reads_yaml` — writes a temp YAML with the fields, calls `load_data_config(tmp)`, asserts `cfg.dataset_id == 851`, `cfg.expected_rows == 35040`, `cfg.mirror_sha256 == "22b56a...51cb"`, and that `cfg.raw_dir` is a `Path`.
- [ ] **Step 2: Run it, verify it fails** — `uv run pytest tests/test_config.py -v` → FAIL (import/attr error).
- [ ] **Step 3: Implement** `DataConfig(BaseModel)` and `load_data_config` in `src/steel_energy/config.py` (read YAML via `yaml.safe_load`, construct the model; `Path` fields coerced by pydantic). Write `configs/data.yaml` with the Global-Constraints values and paths `data/raw`, `data/processed`, `data/raw/MANIFEST`, `raw_csv_name: Steel_industry_data.csv`, `uci_zip_url: https://archive.ics.uci.edu/static/public/851/steel+industry+energy+consumption.zip`.
- [ ] **Step 4: Run it, verify it passes.**
- [ ] **Step 5: Commit** — `feat: add data config loader`.

### Task 2: End-of-interval timestamp correction + operational day/slot

**Files:**
- Create: `src/steel_energy/data/timestamps.py`
- Test: `tests/test_timestamps.py`

**Interfaces:**
- Produces (all pure, vectorized over a naive `datetime64[ns]` Series):
  - `to_end_of_interval(raw_ts: pd.Series) -> pd.Series` — returns timestamps with every `00:00` time shifted +1 day; all other rows unchanged.
  - `operational_day(ts_end: pd.Series) -> pd.Series` (dtype `datetime64[ns]`, normalized to midnight) — `(ts_end - 15min).dt.normalize()`.
  - `slot_of_day(ts_end: pd.Series) -> pd.Series[int]` — `((ts_end - 15min) - operational_day) / 15min`, values `0..95`.
  - `RAW_DATE_FORMAT = "%d/%m/%Y %H:%M"`, `INTERVAL = pd.Timedelta("15min")`.

- [ ] **Step 1: Write the failing tests** in `tests/test_timestamps.py`:
  - `test_midnight_row_shifts_plus_one_day`: input `[2018-01-01 23:45, 2018-01-01 00:00, 2018-01-02 00:15]` → `to_end_of_interval` gives `[2018-01-01 23:45, 2018-01-02 00:00, 2018-01-02 00:15]`.
  - `test_year_boundary_midnight` (Review Focus 1): input `2018-12-31 00:00` → `2019-01-01 00:00`.
  - `test_operational_day_and_slot`: for `ts_end = 2018-01-02 00:00` → `operational_day == 2018-01-01`, `slot == 95`; for `2018-01-01 00:15` → `operational_day == 2018-01-01`, `slot == 0`; for `2018-01-01 23:45` → `slot == 94`.
  - `test_non_midnight_unchanged`: `2018-03-05 13:30` unchanged by `to_end_of_interval`.
- [ ] **Step 2: Run, verify they fail.**
- [ ] **Step 3: Implement** the three functions in `src/steel_energy/data/timestamps.py` (mask `raw_ts.dt.time == time(0,0)` for the +1-day shift; the rest is arithmetic). No sorting here — ordering is the caller's job (Task 4), done on the corrected timestamp.
- [ ] **Step 4: Run, verify they pass.**
- [ ] **Step 5: Commit** — `feat: add end-of-interval timestamp correction`.

### Task 3: Pandera schema + consistency checks

**Files:**
- Create: `src/steel_energy/data/schema.py`
- Test: `tests/test_schema.py`
- Create: `tests/conftest.py` (a `valid_frame` fixture: a small in-code corrected DataFrame — a handful of rows with correct `timestamp`, `operational_day`, `slot`, `NSM`, `Day_of_week`, `WeekStatus`, non-negative values, valid `Load_Type`).

**Interfaces:**
- Consumes: Task 2 functions (to build the fixture frame).
- Produces:
  - `LOAD_TYPES = ("Light_Load", "Medium_Load", "Maximum_Load")`.
  - `raw_schema: pandera.pandas.DataFrameSchema` — per-column dtype + range checks (`Usage_kWh ≥ 0`, both kVarh ≥ 0, both power factors in `[0, 100]`, `Load_Type` in `LOAD_TYPES`, `WeekStatus` in `{Weekday, Weekend}`) plus wide checks: `NSM == timestamp.hour*3600 + timestamp.minute*60`; `Day_of_week == operational_day.weekday name`; `WeekStatus == Weekend iff Day_of_week in {Saturday, Sunday}`.
  - `validate_frame(df: pd.DataFrame) -> pd.DataFrame` — runs `raw_schema.validate(df, lazy=True)`, returns it.
  - `check_dataset_level(df: pd.DataFrame, expected_rows: int | None) -> None` — raises `ValueError` unless: `timestamp` strictly increasing, unique, gap-free at 15-min; and if `expected_rows` is not None, `len(df) == expected_rows` and coverage is `2018-01-01 00:15 … 2019-01-01 00:00`.

- [ ] **Step 1: Write the failing tests** in `tests/test_schema.py`:
  - `test_valid_frame_passes`: `validate_frame(valid_frame)` returns without error; `check_dataset_level(valid_frame, None)` passes.
  - `test_negative_usage_rejected`, `test_power_factor_out_of_range_rejected`, `test_unknown_load_type_rejected`: mutate one row, expect `pandera.errors.SchemaErrors`.
  - `test_nsm_inconsistent_rejected` (Review Focus 5): set a row's `NSM` wrong → `SchemaErrors`.
  - `test_gap_in_timestamps_rejected`: drop a middle row → `check_dataset_level(..., None)` raises `ValueError`.
- [ ] **Step 2: Run, verify they fail.**
- [ ] **Step 3: Implement** `schema.py`. Use `pandera.pandas`. Wide checks via `pa.Check(lambda df: ...)` at schema level with `element_wise=False`.
- [ ] **Step 4: Run, verify they pass.**
- [ ] **Step 5: Commit** — `feat: add pandera schema and dataset-level checks`.

### Task 4: Raw read + processed build + fixture CSV

**Files:**
- Create: `src/steel_energy/data/load.py`
- Create: `tests/fixtures/make_mini.py` (generator, kept for reproducibility) and its output `tests/fixtures/mini_steel.csv` (BOM, two full operational days — Mon 2018-01-01 and Tue 2018-01-02, 96 rows each incl. the `00:00` rows — with correct `NSM`/`Day_of_week`/`WeekStatus` and plausible values).
- Test: `tests/test_load.py`

**Interfaces:**
- Consumes: Task 2 (`RAW_DATE_FORMAT`, correction fns), Task 3 (`validate_frame`, `check_dataset_level`).
- Produces:
  - `read_raw_csv(path: Path) -> pd.DataFrame` — `pd.read_csv(path, encoding="utf-8-sig")`, parse `date` with `RAW_DATE_FORMAT` into a naive datetime column `date`.
  - `build_processed(raw_df: pd.DataFrame, expected_rows: int | None = None) -> pd.DataFrame` — add `timestamp` (= `to_end_of_interval(date)`), `operational_day`, `slot`; sort ascending by `timestamp`, reset index; `validate_frame`; `check_dataset_level(expected_rows)`; return.
  - `write_processed_parquet(df: pd.DataFrame, path: Path) -> Path` — `df.to_parquet(path)` (pyarrow), return `path`.

- [ ] **Step 1: Write the fixture generator** `tests/fixtures/make_mini.py` and run it to emit `mini_steel.csv`; eyeball that it has a BOM, 192 rows, and two `…/… 00:00` rows.
- [ ] **Step 2: Write the failing tests** in `tests/test_load.py`:
  - `test_read_raw_csv_strips_bom` (Review Focus 3): columns include `date` (not `﻿date`); `len == 192`.
  - `test_build_processed_orders_and_derives`: after `build_processed`, `timestamp` is strictly increasing; the first row's `operational_day == 2018-01-01` and `slot == 0`; the `00:00` row originally dated `2018-01-01` now has `timestamp == 2018-01-02 00:00` and `slot == 95`.
  - `test_build_processed_round_trip_parquet`: `write_processed_parquet` then `pd.read_parquet` preserves `timestamp`, `operational_day`, `slot`.
- [ ] **Step 3: Run, verify they fail.**
- [ ] **Step 4: Implement** `load.py`.
- [ ] **Step 5: Run, verify they pass.**
- [ ] **Step 6: Commit** — `feat: add raw reader, processed builder and test fixture`.

### Task 5: Ingest — download, hash, manifest

**Files:**
- Create: `src/steel_energy/data/ingest.py`
- Test: `tests/test_ingest.py`

**Interfaces:**
- Consumes: Task 1 (`DataConfig`).
- Produces:
  - `sha256_file(path: Path) -> str`.
  - `Fetcher = Callable[[str], bytes]`; `download_raw(cfg: DataConfig, *, force: bool = False, uci_fetch: Fetcher | None = None, mirror_fetch: Fetcher | None = None) -> Path` — the fetchers are injected for tests; defaults do real HTTP (UCI zip → extract `raw_csv_name`; mirror → raw bytes). Behavior: if the raw file exists, its hash matches `MANIFEST`, and not `force` → return it unchanged (no fetch). Else try UCI; fall back to mirror **only if** `sha256(mirror_bytes) == cfg.mirror_sha256`; if both present and differ, keep UCI. Write bytes to `cfg.raw_dir/cfg.raw_csv_name`, write `cfg.manifest_path`.
  - `write_manifest(path: Path, *, name: str, sha256: str, source: str) -> None` — JSON `{name, sha256, source, downloaded_at}`.

- [ ] **Step 1: Write the failing tests** in `tests/test_ingest.py` (no network — inject fetchers returning the fixture bytes):
  - `test_download_writes_file_and_manifest`: `uci_fetch` returns fixture CSV bytes → file written under `tmp raw_dir`, `MANIFEST` JSON has matching `sha256` and `source == "uci"`.
  - `test_mirror_rejected_on_hash_mismatch` (Review Focus 2): `uci_fetch` raises, `mirror_fetch` returns bytes whose hash ≠ `cfg.mirror_sha256` → raises `ValueError`, nothing written.
  - `test_mirror_accepted_on_hash_match`: set `cfg.mirror_sha256` to the fixture's real hash, `uci_fetch` raises, `mirror_fetch` returns fixture bytes → written, `source == "mirror"`.
  - `test_rerun_is_idempotent` (Review Focus 4): after a successful run, a second call with a fetcher that raises if called returns the same path without fetching; with `force=True` it fetches again.
  - `test_integration_real_download` — marked `@pytest.mark.integration` and skipped when offline (try a short real fetch; `pytest.skip` on network error): downloads the real dataset, asserts `len == 35040` after `build_processed(..., expected_rows=35040)`. (This is the C-plan integration test.)
- [ ] **Step 2: Run, verify the offline tests fail; integration test skips.**
- [ ] **Step 3: Implement** `ingest.py`. Real UCI fetch: `urllib`/`zipfile` on `uci_zip_url`; real mirror fetch: GET `mirror_url`. Register the `integration` marker in `pyproject.toml` `[tool.pytest.ini_options] markers`.
- [ ] **Step 4: Run, verify offline tests pass.**
- [ ] **Step 5: Commit** — `feat: add dataset ingest with sha-256 manifest`.

### Task 6: CLI `ingest` command + entry point + mypy overrides

**Files:**
- Modify: `src/steel_energy/cli.py` (created here if absent)
- Modify: `pyproject.toml` (add `[project.scripts]` and mypy import overrides, pytest markers)
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: Task 1 (`load_data_config`), Task 4 (`read_raw_csv`, `build_processed`, `write_processed_parquet`), Task 5 (`download_raw`).
- Produces: `app = typer.Typer()`; command `ingest(force: bool = False, config: Path = Path("configs/data.yaml")) -> None` that runs download → read → build → write parquet and prints a one-line summary. Entry point `steel = "steel_energy.cli:app"`.

- [ ] **Step 1: Write the failing tests** in `tests/test_cli.py` (use `typer.testing.CliRunner`; monkeypatch `steel_energy.data.ingest.download_raw` to drop the fixture CSV into a temp raw dir and point config paths at `tmp_path`):
  - `test_cli_ingest_writes_processed`: `runner.invoke(app, ["ingest"])` exits 0 and a Parquet file exists under the temp processed dir.
  - `test_cli_help_lists_ingest`: `runner.invoke(app, ["--help"])` output contains `ingest`.
- [ ] **Step 2: Run, verify they fail.**
- [ ] **Step 3: Implement** the `ingest` command; add `[project.scripts] steel = "steel_energy.cli:app"`; add `[[tool.mypy.overrides]] ignore_missing_imports` for any imported lib mypy flags as stub-less (e.g. `ucimlrepo.*` if used, else trim); add the `integration` marker.
- [ ] **Step 4: Run, verify they pass; then run the whole gate** — `uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest -m "not integration"`.
- [ ] **Step 5: Commit** — `feat: wire steel ingest CLI command and entry point`.

### Task 7: Korea 2018 holiday calendar (external reference)

**Files:**
- Create: `src/steel_energy/data/holidays_kr.py`
- Create (committed output): `data/external/kr_holidays_2018.csv`
- Test: `tests/test_holidays.py`

**Interfaces:**
- Produces:
  - `build_kr_holidays_2018() -> pd.DataFrame` — columns `date` (datetime64, midnight) and `name` (str), one row per South-Korea public holiday in 2018, from the `holidays` package (`holidays.SouthKorea(years=2018)` / `holidays.KR`).
  - `write_holidays_csv(df: pd.DataFrame, path: Path) -> Path`.
  - `load_holidays(path: Path) -> pd.DataFrame` — read the committed CSV back (dates parsed).

**Why committed:** `design.md` stores the holiday calendar as a fixed versioned file in `data/external/` so training and serving see the same calendar regardless of the installed `holidays` version. `data/external/` is git-ignored except `.gitkeep`; add a negation for this file so it is tracked.

- [ ] **Step 1: Write the failing tests** in `tests/test_holidays.py`: `test_new_year_is_holiday` (`2018-01-01` present), `test_count_reasonable` (12 ≤ rows ≤ 25), `test_round_trip` (`write_holidays_csv` then `load_holidays` preserves dates).
- [ ] **Step 2: Run, verify they fail.**
- [ ] **Step 3: Implement** `holidays_kr.py`; run the builder to emit `data/external/kr_holidays_2018.csv`; add `!data/external/kr_holidays_2018.csv` to `.gitignore`.
- [ ] **Step 4: Run, verify they pass.**
- [ ] **Step 5: Commit** — `feat: add committed Korea 2018 holiday calendar`.

> **Deferred:** the tariff-period table (`design.md`: "diturunkan dari data latih") is **not** built in M1 — it needs the validated training split, which arrives in M2. Noted here so M2 picks it up.

---

## Gate M1 (from design.md)

- Pandera validation passes and the timestamp convention is locked by tests (Tasks 2–4).
- `uv run steel ingest` produces `data/raw/<csv>` + `MANIFEST` and a validated `data/processed/*.parquet` on a machine with network (verified once via the integration test / a real run).
- Full local gate green: `ruff` + `ruff format` + `mypy` + `pytest` (unit; integration test run once with network).

## Notes / builder calls (confirm at handoff)

- **Ingest source (touches CLAUDE.md "sumber utama: ucimlrepo").** To make the SHA-256 MANIFEST meaningful and reproducible, ingest downloads the raw **CSV file bytes** (UCI static zip primary; hash-checked mirror fallback), not `ucimlrepo`'s parsed DataFrame (whose bytes are not stable). `ucimlrepo` stays in deps but is unused by the byte-level ingest. This is a reinterpretation of CLAUDE.md worth confirming.
- `configs/data.yaml` is committed (config, not raw data).
- Fixture `mini_steel.csv` (192 rows) is committed test data, separate from `data/raw/`.
