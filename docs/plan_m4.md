# M4 — `Load_Type` Classification Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the Task B classification ladder (B2 calendar-only, B1 with same-interval
electrical readings, plus a schedule-rule-with-ML-correction stage), report the feature ablation
and the deviating-day analysis, and freeze the validation result honestly.

**Architecture:** Task B's leakage rules differ from Task A's: the label is measured at the same
interval as the electrical readings, so B1 may read `Usage_kWh`, kVarh and power factor *for the
interval being classified*, while B2 is day-ahead and may read calendar facts only. `CO2(tCO2)` is
banned in both. The ladder is scored through the frozen deviating-day mask inherited from M2 — not
through each model's own mistakes — so every stage is graded on the same hard subset.

**Tech Stack:** pandas, scikit-learn (`LogisticRegression`), LightGBM (`LGBMClassifier`), MLflow.
No new dependencies.

**Spec:** `docs/design.md` (Task B column contract at the "Kontrak data" table; ladder at
"Tangga model"; gate at "Koreksi gate M4").

## Global Constraints

- Test period 1 Oct – 31 Dec 2018 is locked; train = Jan–Aug, validation = September.
- `CO2(tCO2)` is banned as a feature in both tasks.
- Task B **may** use `Usage_kWh`, kVarh and power factor at the interval being classified (B1);
  B2 is day-ahead and may use calendar + holiday features only.
- Every model is compared against the strongest baseline on the same split; a stage that does not
  improve on the previous one is dropped, and the verdict is recorded.
- The deviating-day subset is **frozen**: it is defined by
  `evaluation.baseline_report.DEVIATING_MASK_SOURCE` (`classify_schedule_holidays`) and must never
  be recomputed from the model under test.
- Gate: **deviating-days macro-F1 ≥ 0.35** (baseline 0.196) **and** overall macro-F1 ≥ 0.938.
- Report results as measured (CLAUDE.md rule 7). Seed 42. One-line Conventional Commit subjects.
- Commands must pass: `uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest -m "not integration"`.

## Measurement caveat this plan must handle

The September deviating subset is **3 days / 288 rows** (train: 30 days / 2880 rows). A macro-F1
on 288 rows is noisy, and the gate sits on it. Therefore the gate number is never reported bare:
Task 8 reports it with a block-bootstrap CI over days **and** alongside the same metric computed
over the four expanding-window CV folds on training data, where 30 deviating days give a far more
stable estimate. If validation clears 0.35 but CV does not, the report says so and the gate is
**not** claimed. This is a reporting requirement, not an excuse to move the target.

## Review Focus

1. **A model graded on its own mistakes.** `deviating_day_mask(df, y_pred)` takes a prediction, so
   passing the model's own output silently redefines the subset per model and makes the comparison
   meaningless. Every stage must be scored on the mask built from `schedule_rule_with_holidays`. → Task 7.
2. **B2 reading a same-interval electrical column.** B2 is day-ahead; a single kVarh column leaking
   in makes its reported number unachievable in production. → Task 1.
3. **Collapse to the majority class.** On deviating rows the rule already scores Medium 0.000 and
   Maximum 0.000; an unweighted model will happily predict Light everywhere and reproduce 0.196.
   Class weighting is required, and a test must prove the model predicts more than one class. → Task 2.
4. **An empty deviating subset.** A split or fold where the rule makes no mistake yields an empty
   mask; the metric must be NaN rather than crash or read as 0.0. → Task 7.
5. **`CO2(tCO2)` reaching either variant.** It is banned for both tasks and is a near-perfect proxy
   for `Usage_kWh`, so it would inflate B1 dramatically. → Task 1.

---

## File structure

| File | Responsibility |
| --- | --- |
| `src/steel_energy/features/classify.py` | The one Task B feature builder; B2 (calendar) and B1 (calendar + same-interval electrical) variants |
| `src/steel_energy/models/classify_logreg.py` | Ladder stage 1: multinomial logistic regression |
| `src/steel_energy/models/classify_lgbm.py` | Ladder stage 2: `LGBMClassifier` |
| `src/steel_energy/models/classify_corrected.py` | Ladder stage 3: schedule rule + ML correction on predicted-deviating days |
| `src/steel_energy/evaluation/ablation.py` | Feature-group ablation required by design.md |
| `src/steel_energy/evaluation/classify_report.py` | Ladder results, frozen deviating mask, gate verdict, frozen JSON |
| `tests/test_no_leakage.py` | Extended with Task B's different column contract |

---

### Task 1: The Task B feature builder

**Files:**
- Create: `src/steel_energy/features/classify.py`
- Test: `tests/test_features_classify.py`; extend `tests/test_no_leakage.py`

**Interfaces:**
- Consumes: `features.calendar.calendar_features`, `CALENDAR_COLUMNS`; `models.schedule.apply_schedule_table`.
- Produces:
  - `CLASSIFY_CALENDAR_COLUMNS: tuple[str, ...]` — slot, day_of_week, is_weekend, is_holiday, is_winter, tariff_period, nsm.
  - `CLASSIFY_ELECTRICAL_COLUMNS = ("Usage_kWh", "Lagging_Current_Reactive.Power_kVarh", "Leading_Current_Reactive_Power_kVarh", "Lagging_Current_Power_Factor", "Leading_Current_Power_Factor")`.
  - `BANNED_FOR_CLASSIFY = ("CO2(tCO2)",)`.
  - `Variant = Literal["B1", "B2"]`.
  - `build_classify_matrix(df, *, holidays, schedule_table, variant) -> tuple[pd.DataFrame, pd.Series]` — features indexed as the input rows, target `df["Load_Type"]`. B2 returns only `CLASSIFY_CALENDAR_COLUMNS`; B1 returns those plus `CLASSIFY_ELECTRICAL_COLUMNS`.

- [ ] **Step 1: Write the failing tests**
  - `test_b2_exposes_only_calendar_columns`: `set(X.columns) == set(CLASSIFY_CALENDAR_COLUMNS)`.
  - `test_b1_adds_the_same_interval_electrical_columns`: B1 columns equal calendar + electrical, and `X["Usage_kWh"]` equals the frame's own `Usage_kWh` row for row.
  - `test_neither_variant_exposes_co2`: `"CO2(tCO2)" not in X.columns` for both variants.
  - `test_the_target_is_the_actual_load_type`: `y.tolist() == df["Load_Type"].tolist()`.
  - `test_rows_are_preserved_one_for_one`: `len(X) == len(df)` and the index matches.
  - In `tests/test_no_leakage.py`: `test_b2_ignores_every_electrical_column` — multiply every electrical column by 1000; the B2 matrix is unchanged (`pd.testing.assert_frame_equal`).
- [ ] **Step 2: Run, verify they fail.**
- [ ] **Step 3: Implement** `classify.py`. `nsm` comes from the frame's `NSM` column; the other calendar columns come from `calendar_features` applied per operational day and joined on `(operational_day, slot)`.
- [ ] **Step 4: Run, verify they pass.**
- [ ] **Step 5: Commit** — `feat: add the task b feature builder`.

---

### Task 2: Stage 1 — logistic regression

**Files:**
- Create: `src/steel_energy/models/classify_logreg.py`
- Test: `tests/test_classify_logreg.py`

**Interfaces:**
- Consumes: Task 1.
- Produces:
  - `ONE_HOT_FEATURES = ("slot", "day_of_week", "tariff_period")`, `BOOLEAN_FEATURES = ("is_weekend", "is_holiday", "is_winter")`.
  - `class LogRegClassifier` with `fit(X, y) -> None`, `predict(X) -> np.ndarray`, `predict_proba(X) -> np.ndarray`.
  - `fit_logreg(X, y, *, seed=42, class_weight="balanced") -> LogRegClassifier`.

A `Pipeline` of `ColumnTransformer(one_hot=OneHotEncoder(handle_unknown="ignore", sparse_output=False), boolean="passthrough", numeric=Pipeline(SimpleImputer(median) -> StandardScaler))` into `LogisticRegression(max_iter=1000, class_weight=class_weight, random_state=seed)`, mirroring `models/forecast_ridge.py` so the two stage-1 models stay recognisably the same shape.

- [ ] **Step 1: Write the failing tests**
  - `test_predictions_are_valid_load_types`: every prediction is in `data.schema.LOAD_TYPES`.
  - `test_balanced_weighting_predicts_more_than_one_class`: on a frame where 85% of rows are `Light_Load`, the fitted model predicts at least two distinct classes — the Review Focus #3 case.
  - `test_imputation_is_fitted_on_training_only`: predicting on a single row with a NaN numeric feature returns a valid label and does not raise.
- [ ] **Step 2: Run, verify they fail.**
- [ ] **Step 3: Implement** `classify_logreg.py`.
- [ ] **Step 4: Run, verify they pass.**
- [ ] **Step 5: Commit** — `feat: add logistic regression classifier`.

---

### Task 3: Stage 2 — LightGBM classifier

**Files:**
- Create: `src/steel_energy/models/classify_lgbm.py`
- Test: `tests/test_classify_lgbm.py`

**Interfaces:**
- Consumes: Task 1.
- Produces:
  - `DEFAULT_CLASSIFY_PARAMS = {"objective": "multiclass", "num_class": 3, "n_estimators": 400, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 20, "class_weight": "balanced", "verbose": -1}`.
  - `CATEGORICAL_FEATURES = ("day_of_week", "tariff_period")`.
  - `class LgbmClassifier` with `fit`, `predict`, `predict_proba`.
  - `fit_lgbm_classifier(X, y, *, params=None, seed=42) -> LgbmClassifier`.

Cast `CATEGORICAL_FEATURES` to `"category"` before fit and predict, as `models/forecast_lgbm.py` does.

- [ ] **Step 1: Write the failing tests**
  - `test_predictions_are_valid_load_types`.
  - `test_a_single_row_frame_predicts`: serving shape — one row in, one label out. (The M3 two-stage model broke on exactly this.)
  - `test_it_beats_the_schedule_rule_on_a_frame_with_a_deviating_day`: on a synthetic frame where one day's labels contradict the tariff schedule, the fitted model's macro-F1 on that day exceeds `schedule_rule_with_holidays`'s.
- [ ] **Step 2: Run, verify they fail.**
- [ ] **Step 3: Implement** `classify_lgbm.py`.
- [ ] **Step 4: Run, verify they pass.**
- [ ] **Step 5: Commit** — `feat: add lightgbm classifier`.

---

### Task 4: Stage 3 — schedule rule with ML correction

**Files:**
- Create: `src/steel_energy/models/classify_corrected.py`
- Test: `tests/test_classify_corrected.py`

**Interfaces:**
- Consumes: Tasks 1 and 3; `models.baselines_classify.schedule_rule_with_holidays`, `deviating_day_mask`.
- Produces:
  - `class CorrectedClassifier` — a day-level detector plus a per-row corrector. `fit(X, y, *, schedule_prediction)` trains a binary `LGBMClassifier` to predict *whether a day deviates from the schedule* (label from `deviating_day_mask(frame, schedule_prediction)`), and trains the stage-2 classifier on the deviating training rows only.
  - `predict(X, *, schedule_prediction) -> np.ndarray` — returns `schedule_prediction` on days the detector calls ordinary, and the corrector's labels on days it calls deviating.
  - `DETECTION_THRESHOLD = 0.5`.
  - `fit_corrected(X, y, *, schedule_prediction, params=None, seed=42) -> CorrectedClassifier`.

This is design.md's stage 3 for Task B: keep the calendar rule where it already works, and spend model capacity only where it fails.

- [ ] **Step 1: Write the failing tests**
  - `test_ordinary_days_keep_the_schedule_prediction`: on a synthetic frame with no deviating day, output equals `schedule_prediction` exactly.
  - `test_a_detected_deviating_day_is_overwritten`: on a frame with one clearly deviating day, the output differs from `schedule_prediction` on that day and matches it elsewhere.
  - `test_the_decision_is_one_per_day`: within any operational day, the choice of source is constant — no day is half-corrected.
  - `test_training_without_a_single_deviating_day_raises`: `ValueError` naming the problem, rather than fitting a corrector on an empty frame.
- [ ] **Step 2: Run, verify they fail.**
- [ ] **Step 3: Implement** `classify_corrected.py`.
- [ ] **Step 4: Run, verify they pass.**
- [ ] **Step 5: Commit** — `feat: add schedule rule with ml correction`.

---

### Task 5: Feature-group ablation

**Files:**
- Create: `src/steel_energy/evaluation/ablation.py`
- Test: `tests/test_ablation.py`

**Interfaces:**
- Consumes: Tasks 1 and 3.
- Produces:
  - `FEATURE_GROUPS: dict[str, tuple[str, ...]]` — `"calendar"`, `"tariff"` (`tariff_period`), `"holiday"` (`is_holiday`), `"electrical"`.
  - `write_ablation(table, path) -> Path` — freezes the table as JSON records, like `write_error_analysis`.
  - `ablate(X_train, y_train, X_score, y_score, *, groups=FEATURE_GROUPS, seed=42) -> pd.DataFrame` — one row per group with columns `group`, `macro_f1_without`, `delta_vs_full`; plus a `full` row. Negative `delta_vs_full` means dropping the group hurt.

design.md: "Ablasi kelompok fitur dilaporkan supaya kontribusi masing-masing terlihat."

- [ ] **Step 1: Write the failing tests**
  - `test_every_group_plus_full_has_a_row`: `set(result["group"]) == set(FEATURE_GROUPS) | {"full"}`.
  - `test_dropping_a_decisive_group_shows_a_negative_delta`: on a frame whose label is determined by `tariff_period`, dropping the `tariff` group gives `delta_vs_full < 0`.
  - `test_the_full_row_has_zero_delta`.
- [ ] **Step 2: Run, verify they fail.**
- [ ] **Step 3: Implement** `ablation.py`.
- [ ] **Step 4: Run, verify they pass.**
- [ ] **Step 5: Commit** — `feat: add classification feature ablation`.

---

### Task 6: Deviating-day analysis

**Files:**
- Modify: `src/steel_energy/evaluation/error_analysis.py`
- Test: `tests/test_error_analysis.py`

**Interfaces:**
- Consumes: `models.baselines_classify.deviating_day_mask`; `evaluation.metrics.per_class_f1`.
- Produces:
  - `classify_confusions(y_true, y_pred, *, operational_day, mask) -> pd.DataFrame` — one row per (true, predicted) pair on the masked rows, with `n`, ordered most frequent first.
  - `deviating_day_table(df, y_pred, *, mask) -> pd.DataFrame` — one row per deviating day: `operational_day`, `day_type`, `is_holiday`, `n_wrong`, `accuracy`, `dominant_true`, `dominant_pred`, so each failure can be explained rather than counted.

- [ ] **Step 1: Write the failing tests**
  - `test_confusions_count_every_masked_mistake`: crafted labels → the (Medium_Load, Light_Load) row has the expected `n`.
  - `test_every_deviating_day_gets_a_row_with_a_reason`: all of `day_type`, `is_holiday`, `dominant_true` non-null.
  - `test_an_empty_mask_gives_an_empty_table_not_a_crash`.
- [ ] **Step 2: Run, verify they fail.**
- [ ] **Step 3: Implement** both functions.
- [ ] **Step 4: Run, verify they pass.**
- [ ] **Step 5: Commit** — `feat: add deviating day analysis`.

---

### Task 7: The classification ladder and its frozen mask

**Files:**
- Create: `src/steel_energy/evaluation/classify_report.py`
- Test: `tests/test_classify_report.py`

**Interfaces:**
- Consumes: Tasks 1–6; `evaluation.baseline_report.DEVIATING_MASK_SOURCE`, `forecast_metrics`'s conventions; `evaluation.stats.block_bootstrap_ci_rows`; `evaluation.metrics.macro_f1_encoded`, `encode_labels`, `macro_f1_on_subset`, `accuracy`, `per_class_f1`.
- Produces:
  - `Fitter = Callable[[pd.DataFrame, pd.Series, pd.Series | None, int], Classifier]` — `(X, y, schedule_prediction, seed)`; stages 1 and 2 ignore `schedule_prediction`, stage 3 requires it.
  - `CLASSIFY_LADDER: tuple[tuple[str, Fitter], ...]` — `("stage1_logreg", …)`, `("stage2_lgbm", …)`, `("stage3_corrected", …)`, each run for both variants.
  - `BASELINE_TO_BEAT = "classify_schedule_holidays"`, `DEVIATING_TARGET_F1 = 0.35`, `OVERALL_FLOOR_F1 = 0.938`.
  - `frozen_deviating_mask(df, *, schedule_table, holidays) -> pd.Series[bool]` — **the** mask, always built from `schedule_rule_with_holidays`, never from the model under test.
  - `classify_metrics(y_true, y_pred, *, operational_day, deviating) -> dict[str, float]` — `accuracy`, `macro_f1`, `macro_f1_ci_low/high`, `macro_f1_deviating_days`, `macro_f1_deviating_ci_low/high`, plus `f1_<class>` per class.
  - `run_classify_ladder(processed, *, train_days, score_days, holidays, schedule_table, variants=("B2","B1")) -> dict[str, dict[str, float]]`.
  - `classify_verdict(results, *, baseline) -> dict[str, str]` — per-stage `kept`/`dropped` on `macro_f1_deviating_days` with the baseline as the stage-0 bar, plus `best_stage`, `best_deviating_f1`, `overall_f1`, `gate_met`, `overall_floor_met`.
  - `classify_report_meta(results, verdict, *, schedule_path, manifest_path) -> dict[str, str]`.

- [ ] **Step 1: Write the failing tests**
  - `test_the_mask_comes_from_the_rule_not_the_model`: pass a deliberately perfect `y_pred`; the mask is unchanged from the rule's own mask — Review Focus #1.
  - `test_an_empty_deviating_mask_gives_nan_not_zero`: Review Focus #4.
  - `test_the_baseline_is_the_bar_the_first_stage_must_clear`: a stage at 0.15 against baseline 0.196 reads `dropped`.
  - `test_the_gate_needs_both_conditions`: deviating 0.40 with overall 0.90 → `gate_met == "no"`; deviating 0.40 with overall 0.94 → `"yes"`.
  - `test_the_verdict_reports_the_measured_number`: `best_deviating_f1` is the measured value formatted to 6 dp, never rounded up.
- [ ] **Step 2: Run, verify they fail.**
- [ ] **Step 3: Implement** `classify_report.py`.
- [ ] **Step 4: Run, verify they pass.**
- [ ] **Step 5: Commit** — `feat: add the classification ladder and gate verdict`.

---

### Task 8: `steel train classify`, the CV cross-check, and the frozen result

**Files:**
- Modify: `src/steel_energy/cli.py`, `src/steel_energy/config.py`
- Modify: `src/steel_energy/evaluation/classify_report.py`
- Create (committed output): `reports/classify_validation.json`
- Test: `tests/test_cli.py`, `tests/test_classify_report.py`

**Interfaces:**
- Consumes: Task 7; `evaluation.splits.expanding_cv_folds`; `evaluation.tracking.log_run`, `sqlite_uri`.
- Produces:
  - `deviating_f1_across_folds(processed, train_days, *, holidays, schedule_table, variant, seed=42) -> tuple[float, float]` — mean and standard deviation of deviating-days macro-F1 over the four expanding-window folds, the stable companion to the 3-day validation figure.
  - New `DataConfig` fields `classify_report_name: str = "classify_validation.json"` and
    `classify_ablation_name: str = "classify_ablation.json"`.
  - CLI: `steel train classify` becomes a supported task alongside `forecast`; writes the frozen report, the ablation table, and logs every stage to MLflow.

The report's `_meta` carries `deviating_days_val`, `deviating_rows_val`, `cv_deviating_f1_mean`, `cv_deviating_f1_sd` next to the gate verdict, so a reader sees the sample size the gate rests on without opening the code.

- [ ] **Step 1: Write the failing tests**
  - `tests/test_cli.py::test_train_classify_is_a_supported_task`: `steel train classify --config <missing data>` fails on the *missing parquet*, not on an unknown task.
  - `tests/test_classify_report.py::test_the_meta_records_the_subset_size`: `_meta` contains `deviating_days_val` and `deviating_rows_val`.
  - `tests/test_classify_report.py::test_cv_cross_check_returns_a_mean_and_a_spread`: on a synthetic frame with enough days, both values are finite and the SD is ≥ 0.
- [ ] **Step 2: Run, verify they fail.**
- [ ] **Step 3: Implement** the CLI command and `deviating_f1_across_folds`.
- [ ] **Step 4: Run, verify they pass.**
- [ ] **Step 5: Run it for real** — `uv run steel train classify --freeze`; record the deviating-days macro-F1 per stage, the CV mean and SD, and the overall macro-F1.
- [ ] **Step 6: Run the whole gate** — ruff, ruff format, mypy, pytest.
- [ ] **Step 7: Update the README** with the measured numbers and the ablation table, whether or not the gate was met.
- [ ] **Step 8: Commit** — `feat: add steel train classify with the frozen ladder result`.

---

## Gate M4

- Deviating-days macro-F1 **≥ 0.35** on validation (baseline 0.196), reported with its bootstrap CI.
- Overall macro-F1 **≥ 0.938** — the improvement on hard days is not paid for with ordinary ones.
- The CV cross-check over the 30 training deviating days is reported next to it; if the two
  disagree, the report says so and the gate is not claimed.
- Every stage kept only if it beat the previous one on the frozen deviating subset; verdict recorded.
- No code path read the test split.
- Feature ablation and the deviating-day table are committed under `reports/`.
- Full local gate green.

**If the gate is missed:** CLAUDE.md rule 7 applies. Write the real number in the README and the
model card, with the deviating-day analysis explaining which days and which classes failed, and do
not move the target.

## Notes / builder calls

- **Variants, not separate ladders.** B2 and B1 run the same three stages on different feature sets.
  B2's number is the honest day-ahead one; B1's is a nowcast and must be labelled as such in the
  report, because the two are not comparable to each other.
- **Why stage 3 is not simply "the best of 1 and 2".** It is the only stage that can improve hard
  days while provably leaving ordinary days untouched, which is exactly the shape of this gate.
- **Tuning is out of scope for M4** unless stages 1–3 all miss the gate; design.md budgets tuning per
  model but the classification ladder is cheap, and the honest limit here is 3 validation days, not
  hyperparameters. If tuning is added, reuse `models/tuning.py`'s Optuna setup and 50-trial cap.
