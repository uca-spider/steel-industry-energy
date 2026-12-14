# M2 — Evaluation Harness & Baselines Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (native) or superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the evaluation harness — splits, rolling-origin backtest, metrics, statistical tests — and every baseline for both tasks, then record and freeze the validation baseline numbers.

**Architecture:** Splits select operational days; the rolling-origin backtest calls a `predict_fn` once per target day, handing it only history truncated at the forecast time (23:45 of D−1), so anti-leakage is enforced structurally rather than by convention. Baselines are plain `predict_fn`s. Metrics and statistics are pure functions over arrays. A `steel evaluate` command runs every baseline on validation, logs each to MLflow, and writes the frozen numbers to a committed JSON that a regression test guards.

**Tech Stack:** pandas, numpy, scikit-learn (F1), scipy (Diebold–Mariano), MLflow (local file store), Typer. All in `uv.lock`.

**Spec:** `docs/design.md` (Desain evaluasi, Fitur & model) and `CLAUDE.md` (rules #1 locked test set, #2 anti-leakage, #3 always a baseline).

## Global Constraints

- Code/comments/commits in **English**; identifiers English.
- **Seed 42** everywhere randomness appears (bootstrap).
- **Test set is locked.** Train = 2018-01-01…2018-08-31 (243 operational days), Validation = 2018-09-01…2018-09-30 (30), Test = 2018-10-01…2018-12-31 (92). Nothing in M2 reads Test; `select_split(df, Split.TEST)` must refuse unless explicitly unlocked.
- **Forecast time = 23:45 of D−1.** Every Task-A feature/baseline for day D sees only timestamps ≤ that moment.
- Schedule/tariff tables are derived from **training data only**.
- Tariff season: `winter = Nov–Feb`, else non-winter (prototype finding).
- MLflow: local file store in `mlruns/`; every run logs params, metrics, seed, git commit, and the raw-data SHA-256 from `data/raw/MANIFEST`.
- No new dependencies beyond the `docs/design.md` stack.
- Metric definitions: MAE, RMSE, WAPE (`sum|e| / sum|y|`), daily-total MAE, P10–P90 coverage; macro-F1, accuracy, per-class F1, F1 on deviating days. **MAPE is not used.**

## Review Focus

1. **Backtest history truncation** — the history handed to `predict_fn` for day D must never contain a timestamp later than 23:45 of D−1, for every day in the range. (Task 4)
2. **Missing lag day** — a target day whose D−7 (or D−1) is absent from history must fail loudly, not silently produce NaNs that flatter the metric. (Task 6)
3. **Test-split guard** — `select_split(df, Split.TEST)` without the explicit unlock must raise, so no M2 code path can read Oct–Dec. (Task 1)
4. **Unseen rule key** — a (season, day_type, slot) combination absent from the training-derived schedule table must fall back deterministically, not raise or yield NaN, when scoring validation. (Task 5)
5. **Bootstrap determinism** — the block bootstrap with seed 42 must return identical bounds across runs, or frozen baseline numbers are not reproducible. (Task 3)

---

### Task 1: Splits and expanding-window CV folds

**Files:**
- Create: `src/steel_energy/evaluation/splits.py`
- Test: `tests/test_splits.py`

**Interfaces:**
- Produces:
  - `class Split(StrEnum)` with `TRAIN`, `VAL`, `TEST`.
  - `SPLIT_RANGES: dict[Split, tuple[pd.Timestamp, pd.Timestamp]]` — inclusive operational-day bounds from Global Constraints.
  - `select_split(df: pd.DataFrame, split: Split, *, unlock_test: bool = False) -> pd.DataFrame` — filters on `operational_day`; raises `PermissionError` for `Split.TEST` unless `unlock_test=True`.
  - `operational_days(df: pd.DataFrame) -> pd.DatetimeIndex` — sorted unique operational days.
  - `expanding_cv_folds(days: pd.DatetimeIndex, n_folds: int = 4, fold_days: int = 14) -> list[tuple[pd.DatetimeIndex, pd.DatetimeIndex]]` — the last `n_folds * fold_days` days form consecutive validation blocks; each fold's train part is every day before its block.

- [ ] **Step 1: Write the failing tests** in `tests/test_splits.py` (build a frame of whole-year operational days from `pd.date_range`, 96 slots is unnecessary — one row per day is enough):
  - `test_split_ranges_cover_expected_day_counts`: train 243, val 30, test 92 days.
  - `test_select_split_train_excludes_september`: no row with `operational_day` in September.
  - `test_select_test_split_refused_by_default` (Review Focus 3): `pytest.raises(PermissionError)`; with `unlock_test=True` it returns 92 days.
  - `test_expanding_cv_folds_are_consecutive_and_expanding`: 4 folds; each val block is 14 days; block *i+1* starts the day after block *i* ends; each fold's train part ends the day before its block and grows.
- [ ] **Step 2: Run, verify they fail.**
- [ ] **Step 3: Implement** `splits.py`.
- [ ] **Step 4: Run, verify they pass.**
- [ ] **Step 5: Commit** — `feat: add data splits and expanding-window CV folds`.

### Task 2: Metrics

**Files:**
- Create: `src/steel_energy/evaluation/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Produces (arrays are `np.ndarray | pd.Series`):
  - `mae(y_true, y_pred) -> float`, `rmse(y_true, y_pred) -> float`, `wape(y_true, y_pred) -> float`.
  - `daily_total_mae(operational_day, y_true, y_pred) -> float` — MAE between per-day sums.
  - `interval_coverage(y_true, lower, upper) -> float` — fraction of actuals within `[lower, upper]`.
  - `accuracy(y_true, y_pred) -> float`, `macro_f1(y_true, y_pred) -> float`, `per_class_f1(y_true, y_pred) -> dict[str, float]`.
  - `macro_f1_on_subset(y_true, y_pred, mask) -> float` — macro-F1 restricted to `mask` (the deviating-day metric).

- [ ] **Step 1: Write the failing tests** in `tests/test_metrics.py` with hand-computed values:
  - `test_mae_rmse_wape_on_known_values`: `y=[10,20,30]`, `p=[12,18,33]` → `mae == 7/3`, `rmse == sqrt((4+4+9)/3)`, `wape == 7/60`.
  - `test_daily_total_mae`: two days, totals differing by 5 and 1 → `3.0`.
  - `test_interval_coverage`: 4 points, 3 inside → `0.75`.
  - `test_macro_f1_matches_sklearn` and `test_per_class_f1_keys`: three classes, one confusion.
  - `test_macro_f1_on_subset_ignores_unmasked_rows`: perfect outside the mask, wrong inside → subset score below the overall score.
- [ ] **Step 2: Run, verify they fail.**
- [ ] **Step 3: Implement** `metrics.py` (use `sklearn.metrics.f1_score(average="macro")` and `accuracy_score`; the rest is numpy).
- [ ] **Step 4: Run, verify they pass.**
- [ ] **Step 5: Commit** — `feat: add forecast and classification metrics`.

### Task 3: Statistics — block bootstrap and Diebold–Mariano

**Files:**
- Create: `src/steel_energy/evaluation/stats.py`
- Test: `tests/test_stats.py`

**Interfaces:**
- Produces:
  - `block_bootstrap_ci(day_values: np.ndarray, statistic: Callable[[np.ndarray], float] = np.mean, *, n_resamples: int = 2000, alpha: float = 0.05, seed: int = 42) -> tuple[float, float]` — resamples whole days (block = 1 day) with replacement; returns the percentile interval.
  - `diebold_mariano(errors_a: np.ndarray, errors_b: np.ndarray, *, power: int = 1) -> tuple[float, float]` — statistic and two-sided p-value on the per-day loss differential (`|e|**power`), using a normal reference.

- [ ] **Step 1: Write the failing tests** in `tests/test_stats.py`:
  - `test_block_bootstrap_is_deterministic` (Review Focus 5): same input and seed → identical bounds across two calls.
  - `test_block_bootstrap_brackets_the_mean`: for 30 day-values, `lo < mean < hi`.
  - `test_diebold_mariano_detects_a_clear_winner`: `errors_a` uniformly smaller than `errors_b` → negative statistic and `p < 0.05`.
  - `test_diebold_mariano_sees_no_difference_for_identical_errors`: identical arrays → `p` near 1 (assert `p > 0.9`).
- [ ] **Step 2: Run, verify they fail.**
- [ ] **Step 3: Implement** `stats.py` (`np.random.default_rng(seed)`; DM statistic `mean(d) / sqrt(var(d)/n)` with `scipy.stats.norm.sf` for the p-value; guard zero variance).
- [ ] **Step 4: Run, verify they pass.**
- [ ] **Step 5: Commit** — `feat: add block bootstrap and Diebold-Mariano test`.

### Task 4: Rolling-origin backtest harness

**Files:**
- Create: `src/steel_energy/evaluation/backtest.py`
- Test: `tests/test_backtest.py`

**Interfaces:**
- Consumes: Task 1 (`operational_days`).
- Produces:
  - `FORECAST_CUTOFF = pd.Timedelta("15min")` — the forecast time for day D is `D - 15min` (i.e. 23:45 of D−1).
  - `forecast_time(target_day: pd.Timestamp) -> pd.Timestamp`.
  - `PredictFn = Callable[[pd.DataFrame, pd.Timestamp], np.ndarray]` — receives truncated history and the target day, returns 96 values ordered by slot.
  - `rolling_origin_forecast(df: pd.DataFrame, days: pd.DatetimeIndex, predict_fn: PredictFn) -> pd.DataFrame` — one row per (day, slot) with columns `operational_day`, `slot`, `y_true`, `y_pred`; for each day it passes only `df[df["timestamp"] <= forecast_time(day)]`.

- [ ] **Step 1: Write the failing tests** in `tests/test_backtest.py` (build a synthetic multi-day frame with `timestamp`, `operational_day`, `slot`, `Usage_kWh`):
  - `test_history_never_exceeds_forecast_time` (Review Focus 1): a `predict_fn` that records `history["timestamp"].max()` per call; assert each recorded max `<= forecast_time(day)` and that the target day's own rows are absent.
  - `test_returns_96_rows_per_day_with_true_values_aligned`: output has `96 * len(days)` rows and `y_true` equals the frame's `Usage_kWh` for each (day, slot).
  - `test_predict_fn_receiving_wrong_length_raises`: a `predict_fn` returning 10 values → `ValueError`.
- [ ] **Step 2: Run, verify they fail.**
- [ ] **Step 3: Implement** `backtest.py`.
- [ ] **Step 4: Run, verify they pass.**
- [ ] **Step 5: Commit** — `feat: add rolling-origin backtest harness`.

### Task 5: Schedule / tariff-period table from training data

**Files:**
- Create: `src/steel_energy/models/schedule.py`
- Create (committed output): `data/external/tariff_periods.csv`
- Modify: `.gitignore` (negate the new external file)
- Test: `tests/test_schedule.py`

**Interfaces:**
- Consumes: Task 1 (`select_split`), M1 `load_holidays`.
- Produces:
  - `is_winter(operational_day: pd.Series) -> pd.Series[bool]` — months 11, 12, 1, 2.
  - `day_type(operational_day: pd.Series, *, holidays: set[pd.Timestamp] | None = None) -> pd.Series` — `"Sunday"`, `"Saturday"` or `"Weekday"`; when `holidays` is given, a holiday becomes `"Sunday"`.
  - `build_schedule_table(train_df: pd.DataFrame, *, holidays: set[pd.Timestamp] | None = None) -> pd.DataFrame` — columns `winter`, `day_type`, `slot`, `Load_Type`: the modal `Load_Type` per key, derived from training rows only.
  - `write_schedule_table(table, path) -> Path`, `load_schedule_table(path) -> pd.DataFrame`.
  - `apply_schedule_table(df, table, *, holidays=None, fallback="Light_Load") -> pd.Series` — looks each row's key up in the table; unseen keys get `fallback`.

> **Builder call:** `design.md` says "musim × jenis hari × slot" without fixing "jenis hari". This plan uses three day types (Sunday / Saturday / Weekday), a superset of the prototype's Sunday-or-not, so the rule can only be at least as accurate.

- [ ] **Step 1: Write the failing tests** in `tests/test_schedule.py`:
  - `test_is_winter_covers_nov_to_feb`: Nov/Dec/Jan/Feb true; Mar and Oct false.
  - `test_day_type_maps_holiday_to_sunday`: a Wednesday holiday → `"Sunday"`; without the holiday set → `"Weekday"`.
  - `test_build_schedule_table_takes_the_mode`: a tiny train frame where one key has 2×`Medium_Load` and 1×`Light_Load` → table says `Medium_Load`.
  - `test_apply_schedule_table_uses_fallback_for_unseen_key` (Review Focus 4): apply to a row whose key is missing → `"Light_Load"`, no exception, no NaN.
  - `test_round_trip`: write then load preserves the table.
- [ ] **Step 2: Run, verify they fail.**
- [ ] **Step 3: Implement** `schedule.py`; generate `data/external/tariff_periods.csv` from the **train split** of the real processed Parquet and add the `.gitignore` negation.
- [ ] **Step 4: Run, verify they pass.**
- [ ] **Step 5: Commit** — `feat: derive tariff-period schedule table from training data`.

### Task 6: Task-A forecast baselines

**Files:**
- Create: `src/steel_energy/models/baselines_forecast.py`
- Test: `tests/test_baselines_forecast.py`

**Interfaces:**
- Consumes: Task 4 (`PredictFn` shape), Task 5 (`day_type`).
- Produces three `PredictFn`s over `Usage_kWh`:
  - `yesterday(history, target_day) -> np.ndarray` — same slot on D−1.
  - `last_week(history, target_day) -> np.ndarray` — same slot on D−7.
  - `average_profile(history, target_day, *, weeks: int = 4) -> np.ndarray` — per-slot mean over the last `weeks` days of the same `day_type` strictly before `target_day`.
  - Each raises `ValueError` naming the missing day when its required source day is absent from history.

- [ ] **Step 1: Write the failing tests** in `tests/test_baselines_forecast.py` (synthetic history where each day's slot value encodes the day, e.g. `value = day_offset * 100 + slot`):
  - `test_yesterday_returns_previous_day_profile` and `test_last_week_returns_d_minus_7_profile`: exact arrays.
  - `test_average_profile_averages_same_day_type_only`: Sundays differ from weekdays; the Sunday target averages only Sundays.
  - `test_missing_source_day_raises` (Review Focus 2): history lacking D−7 → `ValueError` mentioning the date.
- [ ] **Step 2: Run, verify they fail.**
- [ ] **Step 3: Implement** `baselines_forecast.py`.
- [ ] **Step 4: Run, verify they pass.**
- [ ] **Step 5: Commit** — `feat: add forecast baselines`.

### Task 7: Task-B classification baselines

**Files:**
- Create: `src/steel_energy/models/baselines_classify.py`
- Test: `tests/test_baselines_classify.py`

**Interfaces:**
- Consumes: Task 5 (`build_schedule_table`, `apply_schedule_table`), M1 `load_holidays`.
- Produces:
  - `majority_class(df: pd.DataFrame) -> pd.Series` — always `"Light_Load"`.
  - `schedule_rule(df, table) -> pd.Series` — `apply_schedule_table` without holidays.
  - `schedule_rule_with_holidays(df, table, holidays) -> pd.Series` — holidays treated as Sunday.
  - `deviating_day_mask(df: pd.DataFrame, y_pred: pd.Series) -> pd.Series[bool]` — True for every row of an operational day on which `y_pred` differs from `Load_Type` at least once (the "deviating days" the model must earn its keep on).

- [ ] **Step 1: Write the failing tests** in `tests/test_baselines_classify.py`:
  - `test_majority_class_is_constant`.
  - `test_schedule_rule_reproduces_training_pattern`: build the table from a frame, apply it back, expect exact agreement.
  - `test_holiday_variant_differs_on_a_holiday`: a holiday weekday row predicted as Sunday's label.
  - `test_deviating_day_mask_flags_whole_day`: one wrong interval marks all that day's rows and no other day's.
- [ ] **Step 2: Run, verify they fail.**
- [ ] **Step 3: Implement** `baselines_classify.py`.
- [ ] **Step 4: Run, verify they pass.**
- [ ] **Step 5: Commit** — `feat: add classification baselines`.

### Task 8: MLflow run logging

**Files:**
- Create: `src/steel_energy/evaluation/tracking.py`
- Test: `tests/test_tracking.py`

**Interfaces:**
- Produces:
  - `git_commit() -> str` — short SHA via `git rev-parse --short HEAD`, or `"unknown"` outside a repo.
  - `raw_data_sha256(manifest_path: Path) -> str | None` — the `sha256` recorded in `data/raw/MANIFEST`, or None when absent.
  - `log_run(experiment: str, run_name: str, *, params: dict[str, object], metrics: dict[str, float], tracking_uri: str, manifest_path: Path, seed: int = 42) -> str` — starts an MLflow run under `experiment`, logs params + metrics + `seed`, `git_commit` and `data_sha256` tags, returns the run id.

- [ ] **Step 1: Write the failing tests** in `tests/test_tracking.py` (point `tracking_uri` at `tmp_path`, so nothing touches the real `mlruns/`):
  - `test_log_run_records_params_metrics_and_tags`: read the run back with `mlflow.tracking.MlflowClient` and assert a param, a metric, and the `seed`/`git_commit` tags.
  - `test_raw_data_sha256_returns_none_when_manifest_missing`.
- [ ] **Step 2: Run, verify they fail.**
- [ ] **Step 3: Implement** `tracking.py`.
- [ ] **Step 4: Run, verify they pass.**
- [ ] **Step 5: Commit** — `feat: add MLflow run logging helper`.

### Task 9: `steel evaluate` and frozen validation baselines

**Files:**
- Modify: `src/steel_energy/cli.py`
- Modify: `src/steel_energy/config.py` and `configs/data.yaml` — add `holidays_path` (`data/external/kr_holidays_2018.csv`) and `schedule_path` (`data/external/tariff_periods.csv`) to `DataConfig`, so the command resolves both from config rather than hardcoding.
- Create: `src/steel_energy/evaluation/baseline_report.py`
- Create (committed output): `reports/baselines_validation.json`
- Test: `tests/test_baseline_report.py`, `tests/test_frozen_baselines.py`

> `.gitignore` needs no change: only `reports/final/` is ignored, so `reports/baselines_validation.json` is already tracked-eligible. Verify with `git check-ignore` before committing.

**Interfaces:**
- Consumes: Tasks 1–8.
- Produces:
  - `evaluate_baselines(processed: pd.DataFrame, *, split: Split = Split.VAL, holidays_path: Path, schedule_path: Path) -> dict[str, dict[str, float]]` — maps baseline name → metric dict for both tasks (forecast baselines scored through the rolling-origin backtest; classification baselines scored per row, plus macro-F1 on deviating days).
  - `write_baseline_report(results, path) -> Path`.
  - CLI command `evaluate(config: Path = Path("configs/data.yaml"), freeze: bool = False)` — loads the processed Parquet, runs `evaluate_baselines` on **validation**, logs each baseline to MLflow, prints a table, and with `--freeze` writes `reports/baselines_validation.json`.

- [ ] **Step 1: Write the failing tests**:
  - `tests/test_baseline_report.py::test_evaluate_baselines_returns_all_baselines` — on a synthetic multi-week frame, the result has keys for the three forecast and three classification baselines, each with its primary metric (`mae` / `macro_f1`) as a finite float.
  - `tests/test_baseline_report.py::test_write_and_read_report_round_trip`.
  - `tests/test_config.py::test_config_exposes_external_paths` — `load_data_config` returns `holidays_path` and `schedule_path` as `Path`s.
  - `tests/test_frozen_baselines.py::test_frozen_baselines_match_committed_values` — **skipped** when `data/processed/steel.parquet` is absent (so CI without data stays green); otherwise recomputes validation baselines and asserts each primary metric matches `reports/baselines_validation.json` within `1e-9`.
- [ ] **Step 2: Run, verify they fail.**
- [ ] **Step 3: Implement** `baseline_report.py` and the `evaluate` CLI command.
- [ ] **Step 4: Run, verify they pass**; then run `uv run steel evaluate --freeze` on the real processed data to produce the committed JSON, and re-run the frozen test so it compares against real numbers.
- [ ] **Step 5: Run the whole gate** — `uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest -m "not integration"`.
- [ ] **Step 6: Commit** — `feat: add steel evaluate with frozen validation baselines`.

---

## Gate M2 (from design.md)

- Validation baseline numbers for both tasks recorded in MLflow **and frozen** in `reports/baselines_validation.json`, guarded by a regression test.
- The backtest harness proves, by test, that no forecast baseline ever sees data past 23:45 of D−1.
- No code path read the test split.
- Full local gate green: ruff + ruff format + mypy + pytest.

## Notes / builder calls

- Day type for the schedule rule = Sunday / Saturday / Weekday (see Task 5 note).
- Diebold–Mariano uses a normal reference (no small-sample Harvey correction); with 30+ daily observations this is adequate, and it is only used to compare models, never as the gate.
- The frozen-baselines test skips when the processed Parquet is absent, because `data/` is git-ignored; CI therefore checks the code, and the frozen numbers are checked on any machine that has ingested the data.
