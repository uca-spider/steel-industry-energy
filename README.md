# steel-energy

[![CI](https://github.com/uca-spider/steel-industry-energy/actions/workflows/ci.yml/badge.svg)](https://github.com/uca-spider/steel-industry-energy/actions/workflows/ci.yml)

Day-ahead electricity-consumption forecasting and `Load_Type` classification for the
DAEWOO Steel 2018 dataset (UCI id 851, DOI 10.24432/C52G8C).

> **Status: work in progress — M3 (forecast models) complete, M4 (classification) next.**
> See [docs/design.md](docs/design.md) for the full design and
> [docs/plan_m3.md](docs/plan_m3.md) for the milestone just finished.

## What this project does

- **Task A — Forecast.** Predict `Usage_kWh` for the next day as 96 values at 15-minute
  resolution, issued at 23:45 of day D−1. Primary metric: MAE.
- **Task B — Classification.** Predict the `Load_Type` (Light / Medium / Maximum) of each
  interval, with the real value in detecting days that deviate from the tariff schedule.
  Primary metric: macro-F1.

Both tasks are evaluated without data leakage and are always compared against an honest
baseline. The test period (Oct–Dec 2018) is locked and opened exactly once.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11.

```bash
uv sync          # install dependencies from the lockfile
make check       # lint + type check + tests
```

On Windows without `make`, run the steps directly:

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest
```

```bash
uv run steel ingest            # download from UCI, validate, write parquet
uv run steel evaluate --freeze # score the baselines on validation and freeze them
uv run steel train forecast --tune --freeze   # run the forecast ladder
uv run mlflow ui --backend-store-uri sqlite:///mlruns.db
```

`steel train classify` arrives at M4.

## Results

All numbers are on the **validation split (September 2018)**. The test period
(Oct–Dec 2018) is locked and has not been read. Frozen in
[reports/baselines_validation.json](reports/baselines_validation.json) and
[reports/forecast_validation.json](reports/forecast_validation.json).

### Task A — day-ahead forecast (MAE, kWh per 15-minute interval)

| model | MAE | 95% CI | vs baseline (DM p) | verdict |
|---|---|---|---|---|
| baseline: yesterday | 12.605 | [9.82, 15.41] | | |
| baseline: last week | 11.692 | [9.30, 14.09] | | |
| **baseline: 4-week average profile** | **9.698** | [7.58, 12.01] | | strongest baseline |
| stage 1 — ridge | 11.451 | [10.15, 12.81] | worse, p = 0.053 | **dropped** |
| stage 2 — LightGBM L1 (tuned) | 8.994 | [6.83, 11.19] | better, p = 0.492 | kept |
| **stage 3 — LightGBM quantile (tuned)** | **8.817** | [6.71, 10.94] | better, p = 0.399 | kept — best |
| stage 4 — two-stage production gate | 9.770 | [7.61, 12.05] | worse, p = 0.891 | **dropped** |

**The M3 gate was missed.** The target was MAE ≤ 8.24 (15% below the strongest
baseline); the best model reached **8.817**, a 9.1% improvement rather than the
required 15%. The target has not been moved.

**The improvement over the baseline is not statistically significant.** design.md
mandates the Diebold–Mariano test on daily errors, and it gives **p = 0.399** for
the best stage against the baseline. Stage 3's 2% edge over stage 2 is p = 0.073.
Only stage 2 beating stage 1 (p = 0.020) and ridge losing to the baseline
(p = 0.053) are anywhere near conclusive. So the honest summary is: *the learned
models are probably better than the 4-week average profile, but one month of
validation cannot prove it.* The gate target of 8.24 also falls inside the best
model's 95% CI.

**P10–P90 coverage is 0.629**, well below the required 0.75–0.85 band. The
quantile intervals are too narrow and understate uncertainty. This reproduces on
synthetic data (0.628), so it is a genuine miscalibration rather than a fluke of
September; it is pinned by an `xfail(strict=True)` test and is M5 work.

#### Where the error actually is

Regenerated on every run by `steel train forecast` into
[reports/forecast_error_analysis.json](reports/forecast_error_analysis.json):

- The five days of the **Chuseok holiday window (23–27 Sep)** are 16.7% of
  validation rows but carry **24.8% of all absolute error**. Excluding them MAE is
  **7.958** — *below* the 8.24 gate. The gate was missed on one holiday week.
- Holidays are **over-predicted** (bias +10.40 kWh/interval, MAE 10.45 against
  8.57 on other days): the plant shuts down harder than the model expects.
- The **restart day after a shutdown is badly under-predicted**. On 27 Sep the
  plant used 2,810 kWh against 553 predicted, because every lag feature came from
  the idle holiday block. 17 Sep is the same failure (3,310 actual, 1,173 predicted).
- Error peaks in the **afternoon shift**, hours 14–16 (MAE 21.3–21.8, bias −4.7 to
  −6.2 — consistently under-predicting the peak).
- The training period (Jan–Aug) contains only one comparable multi-day shutdown
  (Seollal, 15–17 Feb), so there is very little for the model to learn this from.

Ridge and stage 4 were dropped under CLAUDE.md rule 3. Note that ridge has the
best RMSE (16.81) and by far the best daily-total MAE (516.7 against 653.5): it
hedges toward the mean, which MAE punishes and daily-total accuracy rewards. If
the downstream use were day-ahead energy purchasing rather than interval-level
forecasting, the ranking would invert. For stage 4 there is also a structural
reason beyond the measured number: under MAE the optimal point forecast is the
conditional *median*, while `P(production) × profile` is a conditional *mean*.

### Task B — `Load_Type` classification (macro-F1)

| model | macro-F1 | 95% CI |
|---|---|---|
| baseline: majority class | 0.237 | [0.21, 0.26] |
| baseline: tariff schedule rule | 0.880 | [0.78, 0.96] |
| **baseline: schedule + holidays** | **0.938** | [0.86, 1.00] |

Models for Task B arrive at M4.

## Development

- Dependencies: `uv` with a committed `uv.lock`.
- Quality gate: `make check` (ruff + mypy + pytest), also enforced in CI.
- Pre-commit hooks: `uv run pre-commit install`, then `uv run pre-commit run --all-files`.

## License

[MIT](LICENSE).

## Dataset citation

V E, S., Shin, C., & Cho, Y. (2021). *Steel Industry Energy Consumption* [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C52G8C
