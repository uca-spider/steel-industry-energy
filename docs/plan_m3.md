# M3 Implementation Plan — Forecast Models

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the single shared feature builder and climb the Task-A model ladder until validation MAE ≤ 8.24, or report honestly that it was not reached.

**Architecture:** One global direct model: one row per target interval, slot as a feature, no recursion. Every feature for day D is derived only from data timestamped at or before 23:45 of D−1, enforced by building features through one function (`features/build.py`) that both training and serving call. Models plug into the existing M2 rolling-origin harness as a `PredictFn`, so each ladder stage is scored on exactly the same backtest as the frozen baselines.

**Tech Stack:** pandas, numpy, scikit-learn (Ridge), LightGBM, Optuna, MLflow — all already in the lockfile. No new dependencies.

**Spec:** `docs/design.md` (sections "Kontrak data", "Desain evaluasi", "Fitur & model"). Project rules: `CLAUDE.md`.

## Global Constraints

- Test period 1 Oct – 31 Dec 2018 is locked. No task here reads it. Train = Jan–Aug, validation = Sep.
- Forecast time is 23:45 of D−1. Every feature for day D uses only timestamps ≤ that moment.
- `CO2(tCO2)` is banned. `Usage_kWh`, kVarh and power-factor columns appear only as lags or as aggregates of days strictly before D. Actual `Load_Type` is banned; only the rule-derived tariff period from `data/external/tariff_periods.csv` may be used.
- **Slot 95 of D−1 is never available at forecast time** — that interval ends at 00:00 of day D. Established in M2; `tests/test_no_leakage.py` already pins it.
- One feature builder (`src/steel_energy/features/build.py`) used by training and serving (CLAUDE.md rule 6).
- A ladder stage is kept only if it beats the previous stage on validation (CLAUDE.md rule 3). The bar to beat at stage 0 is `forecast_average_profile_4w`, MAE 9.698, frozen in `reports/baselines_validation.json`.
- Seed = 42 everywhere. Every run logged to MLflow via `evaluation/tracking.log_run`.
- Commit messages are one line, Conventional Commits prefix, no body, no attribution lines.
- Gate before declaring done: `uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest -m "not integration"`.
- No dependency outside `docs/design.md`'s tech stack without asking.

## Review Focus

Input classes the spec implies but which no task's happy-path test exercises. Each has its test assigned to the task that owns the code.

1. **A target day with no D−14 history** (the first fortnight of training). The lag must be NaN and the builder must still return 96 rows, not raise or silently drop the day. → Task 2.
2. **The D−1 aggregate is computed over 95 slots while D−7 has 96.** If the two use different slot windows, `d1_total` and `d7_total` are not comparable and the model learns a phantom step. Both must use slots 0–94. → Task 3.
3. **Ridge cannot consume NaN, and the imputation must be fitted on training only.** Recomputing a median at serving time makes a prediction depend on the serving batch. → Task 5.
4. **Quantile crossing.** Three independently fitted quantile models can emit P10 > P50 > P90, which makes coverage meaningless and intervals nonsensical. → Task 7.
5. **A day where the plant does not produce.** 35 of 243 training days are idle (< 600 kWh). A model that never predicts an idle day is wrong by ~2500 kWh on each, which is the single largest error source in the prototype. → Task 8.

## File structure

| File | Responsibility |
| --- | --- |
| `src/steel_energy/features/calendar.py` | Day-D calendar facts: slot, day of week, holiday, tariff season, rule-derived tariff period |
| `src/steel_energy/features/lags.py` | Same-slot values at D−1, D−2, D−7, D−14 |
| `src/steel_energy/features/aggregates.py` | Whole-day summaries of D−1 and D−7, plus D−1 electrical means |
| `src/steel_energy/features/build.py` | **The** builder: composes the three above into one 96-row frame; builds the training matrix by calling itself per day |
| `src/steel_energy/models/forecaster.py` | `Forecaster` protocol and the bridge that turns a fitted model into a `PredictFn` |
| `src/steel_energy/models/forecast_ridge.py` | Ladder stage 1 |
| `src/steel_energy/models/forecast_lgbm.py` | Ladder stages 2 and 3 (L1 and quantile) |
| `src/steel_energy/models/forecast_twostage.py` | Ladder stage 4 |
| `src/steel_energy/models/tuning.py` | Optuna search over the expanding-window CV folds |
| `src/steel_energy/evaluation/error_analysis.py` | The error breakdowns design.md requires |
| `src/steel_energy/evaluation/forecast_report.py` | Ladder results + gate verdict, frozen to JSON |

---

### Task 1: Day-D calendar features

**Files:**
- Create: `src/steel_energy/features/calendar.py`
- Test: `tests/test_features_calendar.py`

**Interfaces:**
- Consumes: `models.schedule.is_winter`, `day_type`, `apply_schedule_table`, `load_schedule_table`; `data.holidays_kr.load_holidays`.
- Produces:
  - `CALENDAR_COLUMNS: tuple[str, ...]` = `("slot", "day_of_week", "is_weekend", "is_holiday", "is_winter", "tariff_period")`
  - `calendar_features(target_day: pd.Timestamp, *, holidays: set[pd.Timestamp], schedule_table: pd.DataFrame) -> pd.DataFrame` — exactly 96 rows, index 0–95, columns `CALENDAR_COLUMNS`. `day_of_week` is `0`=Monday. `tariff_period` is the string label from the schedule table.

- [ ] **Step 1: Write the failing tests** in `tests/test_features_calendar.py`:
  - `test_returns_96_rows_with_the_declared_columns`: shape `(96, 6)` and `list(result.columns) == list(CALENDAR_COLUMNS)`.
  - `test_slot_runs_0_to_95`: `result["slot"].tolist() == list(range(96))`.
  - `test_holiday_is_flagged_and_switches_the_tariff_period`: for a weekday holiday, `is_holiday` is True on all 96 rows and `tariff_period` equals the Sunday label for that slot.
  - `test_winter_months_are_november_to_february`: `is_winter` True for 2018-01-15 and 2018-12-15, False for 2018-06-15.
  - `test_calendar_needs_no_measurement_data`: the function takes no history argument at all (call it with only a date and the two calendars).
- [ ] **Step 2: Run, verify they fail.**
- [ ] **Step 3: Implement** `calendar.py`. Build a 96-row frame with `operational_day` and `slot`, pass it through `apply_schedule_table` for `tariff_period`, then drop `operational_day`.
- [ ] **Step 4: Run, verify they pass.**
- [ ] **Step 5: Commit** — `feat: add day-D calendar features`.

---

### Task 2: Same-slot lag features

**Files:**
- Create: `src/steel_energy/features/lags.py`
- Test: `tests/test_features_lags.py`

**Interfaces:**
- Consumes: `evaluation.backtest.SLOTS_PER_DAY`.
- Produces:
  - `LAG_DAYS: tuple[int, ...]` = `(1, 2, 7, 14)`
  - `LAG_COLUMNS: tuple[str, ...]` = `("usage_lag_1d", "usage_lag_2d", "usage_lag_7d", "usage_lag_14d")`
  - `lag_features(history: pd.DataFrame, target_day: pd.Timestamp) -> pd.DataFrame` — 96 rows, index 0–95, columns `LAG_COLUMNS`. A slot with no source observation is `NaN`; the function never raises for missing history.

- [ ] **Step 1: Write the failing tests** in `tests/test_features_lags.py`. Use a synthetic history where `Usage_kWh = day_offset * 100 + slot`, so an exact value identifies which day it came from.
  - `test_each_lag_reads_its_own_day`: for a target with 15 days of history, `usage_lag_7d[30] == expected_for_d_minus_7`, and likewise for 1d/2d/14d.
  - `test_slot_95_of_d_minus_1_is_nan` (Global Constraint): history truncated at 23:45 of D−1 → `usage_lag_1d[95]` is NaN while `usage_lag_1d[94]` is not, and `usage_lag_7d[95]` **is** present.
  - `test_missing_source_day_gives_nan_not_an_exception` (Review Focus 1): history of only 3 days → `usage_lag_14d` is all NaN, the frame still has 96 rows, nothing raises.
- [ ] **Step 2: Run, verify they fail.**
- [ ] **Step 3: Implement** `lags.py`. Reindex each source day's `(slot -> Usage_kWh)` onto `range(96)` so absent slots become NaN.
- [ ] **Step 4: Run, verify they pass.**
- [ ] **Step 5: Commit** — `feat: add same-slot lag features`.

---

### Task 3: Daily and electrical aggregates

**Files:**
- Create: `src/steel_energy/features/aggregates.py`
- Test: `tests/test_features_aggregates.py`

**Interfaces:**
- Produces:
  - `PRODUCTION_DAY_KWH = 600.0` — a day is a production day when its total over `AGGREGATE_SLOTS` exceeds this. Derived from the training split only: 34 of 243 days fall below 400 kWh, exactly 1 lands in 400–600, and production days start at 600+. Do not re-tune this on validation.
  - `PRODUCTION_INTERVAL_KWH = 10.0` — an interval counts as producing above this. Training split: 13,536 intervals below 10 kWh, then a sharp drop to 148 in 10–15.
  - `AGGREGATE_SLOTS = range(0, 95)` — slots 0–94. **Both** D−1 and D−7 use this window so the two are comparable, even though D−7 has slot 95 available (Review Focus 2).
  - `ELECTRICAL_COLUMNS: tuple[str, ...]` — the four kVarh and power-factor column names from the processed frame.
  - `AGGREGATE_COLUMNS: tuple[str, ...]` = `d1_total, d1_peak, d1_start_slot, d1_is_production, d7_total, d7_peak, d7_start_slot, d7_is_production, d1_mean_lagging_kvarh, d1_mean_leading_kvarh, d1_mean_lagging_pf, d1_mean_leading_pf`
  - `day_summary(history: pd.DataFrame, day: pd.Timestamp) -> dict[str, float]` — keys `total`, `peak`, `start_slot`, `is_production`. `start_slot` is the first slot in `AGGREGATE_SLOTS` above `PRODUCTION_INTERVAL_KWH`, or `NaN` on an idle day.
  - `aggregate_features(history: pd.DataFrame, target_day: pd.Timestamp) -> pd.DataFrame` — 96 identical rows, index 0–95, columns `AGGREGATE_COLUMNS`. Missing source day → that day's columns are NaN.

- [ ] **Step 1: Write the failing tests** in `tests/test_features_aggregates.py`:
  - `test_day_summary_totals_peak_and_start_slot`: a crafted day where production starts at slot 24 → `start_slot == 24`, `peak` equals the crafted maximum, `total` equals the crafted sum over slots 0–94.
  - `test_idle_day_is_not_a_production_day`: a day flat at 3.0 kWh → `total` ≈ 285, `is_production` is 0.0, `start_slot` is NaN.
  - `test_both_lag_days_use_the_same_slot_window` (Review Focus 2): give D−7 a full 96 slots and D−1 only 0–94, with identical per-slot values → `d1_total == d7_total` exactly.
  - `test_missing_source_day_gives_nan_columns`: history without D−7 → all `d7_*` NaN, `d1_*` populated, 96 rows.
  - `test_electrical_means_cover_only_d_minus_1`: crafted PF/kVarh on D−1 → the four `d1_mean_*` values match the crafted means.
- [ ] **Step 2: Run, verify they fail.**
- [ ] **Step 3: Implement** `aggregates.py`.
- [ ] **Step 4: Run, verify they pass.**
- [ ] **Step 5: Commit** — `feat: add daily and electrical aggregate features`.

---

### Task 4: The single feature builder

**Files:**
- Create: `src/steel_energy/features/build.py`
- Modify: `tests/test_no_leakage.py` — add the per-row feature-leakage tests
- Test: `tests/test_features_build.py`

**Interfaces:**
- Consumes: Tasks 1–3; `evaluation.backtest.forecast_time`, `SLOTS_PER_DAY`.
- Produces:
  - `FEATURE_COLUMNS: tuple[str, ...]` = `CALENDAR_COLUMNS + LAG_COLUMNS + AGGREGATE_COLUMNS`, in that order.
  - `build_day_features(history: pd.DataFrame, target_day: pd.Timestamp, *, holidays: set[pd.Timestamp], schedule_table: pd.DataFrame) -> pd.DataFrame` — 96 rows, columns exactly `FEATURE_COLUMNS` in order. `history` is assumed already cut at the forecast time; the function does not re-cut it.
  - `build_training_matrix(df: pd.DataFrame, days: pd.DatetimeIndex, *, holidays, schedule_table) -> tuple[pd.DataFrame, pd.Series]` — for each day, slices `df` at `forecast_time(day)` and calls `build_day_features`, so training rows are produced by the same code path as serving. Returns `(X, y)` with a `MultiIndex` of `(operational_day, slot)`.

- [ ] **Step 1: Write the failing tests** in `tests/test_features_build.py`:
  - `test_column_order_is_fixed`: `list(X.columns) == list(FEATURE_COLUMNS)`.
  - `test_training_matrix_has_96_rows_per_day`: 10 days → `len(X) == 960`, `len(y) == 960`, index names `["operational_day", "slot"]`.
  - `test_y_is_the_target_days_actual_usage`: `y` for one day equals that day's `Usage_kWh` ordered by slot.
  - `test_training_and_serving_agree`: `build_day_features` on history cut at the forecast time equals the rows `build_training_matrix` produced for the same day — `pd.testing.assert_frame_equal`.
- [ ] **Step 2: Run, verify they fail.**
- [ ] **Step 3: Implement** `build.py` by concatenating the three feature frames on the shared 0–95 index.
- [ ] **Step 4: Run, verify they pass.**
- [ ] **Step 5: Write the leakage tests** in `tests/test_no_leakage.py` — these are the heart of the milestone:
  - `test_features_ignore_everything_after_the_forecast_time`: build features for day D from full history, then from history where every row after `forecast_time(D)` has been multiplied by 1000 — the two frames are identical.
  - `test_features_never_read_banned_columns`: poison `CO2(tCO2)` and `Load_Type` across the whole frame → features unchanged.
  - `test_every_feature_column_is_explained`: `set(FEATURE_COLUMNS)` contains no raw measurement column name, so no same-interval measurement can reach a forecast model.
- [ ] **Step 6: Run the leakage tests, verify they pass**; then mutate `build_day_features` to read one same-day row, confirm the first test goes red, and revert.
- [ ] **Step 7: Commit** — `feat: add the shared forecast feature builder`.

---

### Task 5: Ladder stage 1 — Ridge

**Files:**
- Create: `src/steel_energy/models/forecaster.py`, `src/steel_energy/models/forecast_ridge.py`
- Test: `tests/test_forecaster.py`, `tests/test_forecast_ridge.py`

**Interfaces:**
- Consumes: Task 4; `evaluation.backtest.PredictFn`, `rolling_origin_forecast`.
- Produces:
  - `class Forecaster(Protocol)` — `fit(X: pd.DataFrame, y: pd.Series) -> None`, `predict(X: pd.DataFrame) -> np.ndarray`.
  - `as_predict_fn(model: Forecaster, *, holidays, schedule_table) -> PredictFn` — the single bridge from a fitted model to the backtest harness. Builds the day's features with `build_day_features` and returns 96 predictions.
  - `fit_ridge(X: pd.DataFrame, y: pd.Series, *, alpha: float = 1.0, seed: int = 42) -> Forecaster` — a scikit-learn `Pipeline`: median `SimpleImputer` → `OneHotEncoder` on `slot` and `day_of_week` → `StandardScaler` on the numeric rest → `Ridge`. The imputer is fitted on training data only and reused at predict time (Review Focus 3).

- [ ] **Step 1: Write the failing tests**:
  - `tests/test_forecaster.py::test_as_predict_fn_returns_96_values`: a stub model returning zeros runs through `rolling_origin_forecast` for 3 days without error.
  - `tests/test_forecast_ridge.py::test_ridge_learns_a_slot_profile`: synthetic data where usage depends only on slot → validation MAE under 1.0.
  - `tests/test_forecast_ridge.py::test_imputation_is_fitted_on_training_only` (Review Focus 3): fit on data whose `usage_lag_14d` median is 50, then predict a single row with that lag NaN; the prediction equals the prediction when the lag is explicitly 50.
- [ ] **Step 2: Run, verify they fail.**
- [ ] **Step 3: Implement** `forecaster.py` and `forecast_ridge.py`.
- [ ] **Step 4: Run, verify they pass.**
- [ ] **Step 5: Commit** — `feat: add ridge forecast model`.

---

### Task 6: Ladder stage 2 — LightGBM with L1 loss

**Files:**
- Create: `src/steel_energy/models/forecast_lgbm.py`
- Test: `tests/test_forecast_lgbm.py`

**Interfaces:**
- Consumes: Task 5 (`Forecaster`, `as_predict_fn`).
- Produces:
  - `DEFAULT_LGBM_PARAMS: dict[str, object]` — `objective="regression_l1"`, `n_estimators=400`, `learning_rate=0.05`, `num_leaves=31`, `random_state=42`, `verbose=-1`.
  - `fit_lgbm(X, y, *, params: dict[str, object] | None = None, seed: int = 42) -> Forecaster` — passes NaN through untouched; LightGBM handles missing values natively, so no imputer.
  - `CATEGORICAL_FEATURES: tuple[str, ...]` = `("day_of_week", "tariff_period")`, declared to LightGBM as categorical.

- [ ] **Step 1: Write the failing tests**:
  - `test_lgbm_beats_a_constant_predictor`: on synthetic data with a slot profile plus a weekday effect, MAE is below the MAE of predicting `y.mean()`.
  - `test_lgbm_accepts_nan_lags_without_imputation`: fit and predict on a frame where `usage_lag_14d` is entirely NaN — no exception, finite predictions.
  - `test_seed_makes_fitting_reproducible`: two fits on the same data give identical predictions.
- [ ] **Step 2: Run, verify they fail.**
- [ ] **Step 3: Implement** `forecast_lgbm.py`.
- [ ] **Step 4: Run, verify they pass.**
- [ ] **Step 5: Commit** — `feat: add lightgbm l1 forecast model`.

---

### Task 7: Ladder stage 3 — quantile intervals

**Files:**
- Modify: `src/steel_energy/models/forecast_lgbm.py`
- Test: `tests/test_forecast_lgbm.py`

**Interfaces:**
- Consumes: Task 6.
- Produces:
  - `QUANTILES: tuple[float, float, float]` = `(0.1, 0.5, 0.9)`
  - `fit_quantile_lgbm(X, y, *, params=None, seed=42) -> QuantileForecaster` — three LightGBM models with `objective="quantile"`.
  - `QuantileForecaster.predict_quantiles(X) -> pd.DataFrame` — columns `p10`, `p50`, `p90`, **row-wise sorted ascending** so the three can never cross (Review Focus 4). `predict(X)` returns `p50`, keeping it a `Forecaster`.

- [ ] **Step 1: Write the failing tests**:
  - `test_quantiles_never_cross` (Review Focus 4): on data crafted so the raw p10 model outputs above the raw p90 model for some rows, the returned frame still satisfies `p10 <= p50 <= p90` on every row.
  - `test_coverage_is_near_the_nominal_80_percent`: on synthetic data with known noise, `interval_coverage(y, p10, p90)` falls in 0.70–0.90.
  - `test_predict_returns_the_median`: `predict(X)` equals `predict_quantiles(X)["p50"]`.
- [ ] **Step 2: Run, verify they fail.**
- [ ] **Step 3: Implement** the quantile model; sort the three columns row-wise before returning.
- [ ] **Step 4: Run, verify they pass.**
- [ ] **Step 5: Commit** — `feat: add quantile forecast intervals`.

---

### Task 8: Ladder stage 4 — two-stage production × profile

**Files:**
- Create: `src/steel_energy/models/forecast_twostage.py`
- Test: `tests/test_forecast_twostage.py`

**Interfaces:**
- Consumes: Tasks 4–6; `features.aggregates.PRODUCTION_DAY_KWH`.
- Produces:
  - `fit_two_stage(X, y, *, seed=42) -> TwoStageForecaster` — a LightGBM classifier for `P(day produces)` (label: the target day's own total exceeds `PRODUCTION_DAY_KWH`, one label per day, taken from `y`) times a LightGBM regressor fitted on production days only.
  - `TwoStageForecaster.predict(X) -> np.ndarray` — `P(produces) * profile`, and `predict_production_probability(X) -> np.ndarray` — one probability per day, constant across that day's 96 rows.

This stage targets the prototype's largest error source: the model mispredicting whether the plant runs at all (Review Focus 5). design.md names Sunday 11 Nov 2018 as the example.

- [ ] **Step 1: Write the failing tests**:
  - `test_idle_day_prediction_collapses_towards_zero` (Review Focus 5): synthetic data where Sundays are idle and weekdays produce → predicted Sunday total is under 20% of the predicted weekday total.
  - `test_production_probability_is_constant_within_a_day`: all 96 values for one day are equal.
  - `test_two_stage_beats_single_stage_on_mixed_idle_data`: on data with 30% idle days, two-stage MAE is below `fit_lgbm`'s MAE.
- [ ] **Step 2: Run, verify they fail.**
- [ ] **Step 3: Implement** `forecast_twostage.py`.
- [ ] **Step 4: Run, verify they pass.**
- [ ] **Step 5: Commit** — `feat: add two-stage production and profile forecast`.

---

### Task 9: Optuna tuning over the CV folds

**Files:**
- Create: `src/steel_energy/models/tuning.py`
- Test: `tests/test_tuning.py`

**Interfaces:**
- Consumes: Task 4, Task 6; `evaluation.splits.expanding_cv_folds`, `operational_days`; `evaluation.metrics.mae`.
- Produces:
  - `MAX_TRIALS = 50` (design.md: "maksimal 50 trial per model").
  - `SEARCH_SPACE` — a documented dict of LightGBM ranges: `learning_rate` 0.01–0.2 log, `num_leaves` 15–255, `min_child_samples` 5–100, `feature_fraction` 0.5–1.0, `lambda_l2` 1e-3–10 log.
  - `tune_lgbm(df, train_days, *, holidays, schedule_table, n_trials=MAX_TRIALS, seed=42) -> tuple[dict[str, object], float]` — mean MAE across the four expanding-window folds as the objective, returning the best params and best score. Every trial logged to MLflow.

Tuning uses training days only. The validation split is for stage selection, never for the search.

- [ ] **Step 1: Write the failing tests**:
  - `test_tuning_returns_params_inside_the_search_space`: with `n_trials=3` on a small synthetic frame, every returned key is in `SEARCH_SPACE` and within its declared range.
  - `test_tuning_is_reproducible_for_a_seed`: two runs with `n_trials=3, seed=42` return the same best params.
  - `test_tuning_never_touches_validation_days`: pass a frame whose September rows are poisoned to 1e9; the best score is unchanged versus a clean frame.
- [ ] **Step 2: Run, verify they fail.**
- [ ] **Step 3: Implement** `tuning.py` with `optuna.create_study(sampler=TPESampler(seed=seed), direction="minimize")`.
- [ ] **Step 4: Run, verify they pass.**
- [ ] **Step 5: Commit** — `feat: add optuna tuning for the forecast model`.

---

### Task 10: Mandatory error analysis

**Files:**
- Create: `src/steel_energy/evaluation/error_analysis.py`
- Test: `tests/test_error_analysis.py`

**Interfaces:**
- Consumes: the scored frame from `rolling_origin_forecast` (`operational_day`, `slot`, `y_true`, `y_pred`).
- Produces, per design.md's "Analisis kesalahan wajib":
  - `error_by_hour(scored) -> pd.DataFrame` — MAE per hour of day (slot // 4).
  - `error_by_weekday(scored) -> pd.DataFrame` — MAE per day name.
  - `error_by_day_class(scored, *, holidays) -> pd.DataFrame` — MAE for holiday vs working day.
  - `worst_days(scored, n=10, *, holidays) -> pd.DataFrame` — the n worst days by daily-total absolute error, with columns `operational_day`, `daily_total_error`, `mae`, `is_holiday`, `day_type`, `was_production_day` so each one can be explained rather than merely listed.

- [ ] **Step 1: Write the failing tests**:
  - `test_error_by_hour_has_24_rows_and_averages_four_slots`: crafted errors → row for hour 0 equals the mean of slots 0–3.
  - `test_worst_days_are_ordered_and_limited`: 15 days with known errors → 10 rows, descending, the worst first.
  - `test_worst_days_explain_each_day`: every returned row has non-null `is_holiday`, `day_type` and `was_production_day`.
- [ ] **Step 2: Run, verify they fail.**
- [ ] **Step 3: Implement** `error_analysis.py`.
- [ ] **Step 4: Run, verify they pass.**
- [ ] **Step 5: Commit** — `feat: add forecast error analysis`.

---

### Task 11: `steel train forecast` and the frozen ladder result

**Files:**
- Modify: `src/steel_energy/cli.py`, `src/steel_energy/config.py`, `configs/data.yaml`
- Create: `src/steel_energy/evaluation/forecast_report.py`
- Create (committed output): `reports/forecast_validation.json`
- Test: `tests/test_forecast_report.py`, `tests/test_cli.py`

**Interfaces:**
- Consumes: Tasks 4–10; `evaluation.baseline_report.write_baseline_report`'s JSON conventions; `evaluation.tracking.log_run`, `sqlite_uri`.
- Produces:
  - `LADDER: tuple[tuple[str, Callable[..., Forecaster]], ...]` — `("stage1_ridge", fit_ridge)`, `("stage2_lgbm_l1", fit_lgbm)`, `("stage3_lgbm_quantile", fit_quantile_lgbm)`, `("stage4_two_stage", fit_two_stage)`.
  - `BASELINE_TO_BEAT = "forecast_average_profile_4w"`, `TARGET_MAE = 8.24`.
  - `run_ladder(processed, *, holidays_path, schedule_path, tuned_params=None) -> dict[str, dict[str, float]]` — fits each stage on train, scores it on validation through `rolling_origin_forecast`, and records `mae`, `mae_ci_low`, `mae_ci_high`, `rmse`, `wape`, `daily_total_mae`, plus `coverage_p10_p90` for stage 3.
  - `ladder_verdict(results) -> dict[str, str]` — for each stage, `"kept"` or `"dropped"` against the previous stage (CLAUDE.md rule 3), plus `gate_met` (`"yes"`/`"no"`) against `TARGET_MAE` and `coverage_in_band` against 0.75–0.85.
  - `forecast_report_meta(results, verdict, *, tuned_params, schedule_path, manifest_path) -> dict[str, str]` — the `_meta` block, carrying `split`, `git_commit`, `data_sha256`, `schedule_sha256`, `best_stage`, the verdict, and **`tuned_params` as a JSON string**. M5 retrains "dengan konfigurasi yang sudah dipilih", so the chosen hyperparameters have to survive in a committed file, not only in `mlruns.db` (which is git-ignored).
  - CLI `train(task: str = "forecast", config: Path = Path("configs/data.yaml"), tune: bool = False, freeze: bool = False)`.
  - New `DataConfig` field `forecast_report_name: str = "forecast_validation.json"`.

- [ ] **Step 1: Write the failing tests**:
  - `tests/test_forecast_report.py::test_run_ladder_scores_every_stage`: on a synthetic two-month frame, the result has a key per ladder stage, each with a finite `mae`.
  - `tests/test_forecast_report.py::test_verdict_drops_a_stage_that_does_not_improve`: crafted results where stage 2's MAE exceeds stage 1's → stage 2 is `"dropped"`.
  - `tests/test_forecast_report.py::test_verdict_reports_the_gate_honestly`: results with the best MAE at 9.0 → `gate_met == "no"` (CLAUDE.md rule 7 — the verdict never rounds in our favour).
  - `tests/test_forecast_report.py::test_meta_carries_the_tuned_params`: `forecast_report_meta(..., tuned_params={"num_leaves": 63})` round-trips through JSON so M5 can read the chosen configuration back.
  - `tests/test_cli.py::test_train_rejects_an_unknown_task`: `steel train classify` exits non-zero with a message naming the supported tasks, since Task B is M4.
- [ ] **Step 2: Run, verify they fail.**
- [ ] **Step 3: Implement** `forecast_report.py` and the `train` command.
- [ ] **Step 4: Run, verify they pass.**
- [ ] **Step 5: Run it for real** — `uv run steel train forecast --tune --freeze` on the processed parquet, then record the resulting MAE per stage.
- [ ] **Step 6: Run the whole gate** — ruff, ruff format, mypy, pytest.
- [ ] **Step 7: Commit** — `feat: add steel train forecast with the frozen model ladder`.

---

## Gate M3 (from design.md)

- Validation MAE ≥ 15% below the strongest baseline: **MAE ≤ 8.24**.
- P10–P90 coverage between 75% and 85%.
- Every stage kept only if it beat the previous one on validation; the verdict is recorded, not implied.
- `tests/test_no_leakage.py` proves per row that no feature for day D uses data after 23:45 of D−1.
- No code path read the test split.
- Full local gate green.

**If the gate is missed:** CLAUDE.md rule 7 applies. Write the real number in the README and the model card, with the error analysis explaining where the MAE went, and do not move the target.

## Notes / builder calls

- `PRODUCTION_DAY_KWH = 600.0` and `PRODUCTION_INTERVAL_KWH = 10.0` come from the training split's bimodality (34 days < 400 kWh, 1 day in 400–600, production from 600 up; 13,536 intervals < 10 kWh then a sharp drop). They are plan decisions, not spec values, and must not be re-tuned on validation.
- Both D−1 and D−7 aggregates use slots 0–94 so the pair stays comparable, even though D−7's slot 95 is available.
- Ridge needs imputation and LightGBM does not; the imputer therefore lives inside the Ridge pipeline, not in the feature builder, so the builder stays the single untouched source of features.
- SHAP is deferred to M5 per design.md's milestone list, not built here.
- M3 persists a *configuration*, not a fitted model file. design.md has M5 retrain on Jan–Sep with the chosen configuration, and M6 serve from that, so no `.pkl` is written here — but the tuned parameters must reach M5 through the committed report.
