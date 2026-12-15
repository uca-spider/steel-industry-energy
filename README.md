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

| model | MAE | 95% CI | verdict |
|---|---|---|---|
| baseline: yesterday | 12.605 | [9.82, 15.41] | |
| baseline: last week | 11.692 | [9.30, 14.09] | |
| **baseline: 4-week average profile** | **9.698** | [7.58, 12.01] | strongest baseline |
| stage 1 — ridge | 11.451 | [10.15, 12.81] | kept |
| stage 2 — LightGBM L1 (tuned) | 8.994 | [6.83, 11.19] | kept |
| **stage 3 — LightGBM quantile (tuned)** | **8.817** | [6.71, 10.94] | kept — best |
| stage 4 — two-stage production gate | 9.770 | [7.61, 12.05] | **dropped** |

**The M3 gate was missed.** The target was MAE ≤ 8.24 (15% below the strongest
baseline); the best model reached **8.817**, a 9.1% improvement on the baseline
rather than the required 15%. The target has not been moved. Note that 8.24
falls inside the best model's 95% confidence interval, so the shortfall is not
statistically decisive — but the measured number is the one that counts.

**P10–P90 coverage is 0.629**, below the required 0.75–0.85 band: the quantile
intervals are too narrow and currently understate the uncertainty.

#### Where the error actually is

The mandatory error analysis
([`evaluation/error_analysis.py`](src/steel_energy/evaluation/error_analysis.py))
shows the error is concentrated, not diffuse:

- The five days of the **Chuseok holiday window (23–27 Sep)** are 16.7% of
  validation rows but carry **24.7% of all absolute error**. Excluding them, MAE
  is 8.430.
- Holidays are **over-predicted** (bias +10.7 kWh/interval): the plant shuts down
  harder than the model expects.
- The **restart day after a shutdown is badly under-predicted**. On 27 Sep the
  plant used 2,810 kWh against 330 predicted, because every lag feature came
  from the idle holiday block.
- The training period (Jan–Aug) contains only one comparable multi-day shutdown
  (Seollal, 15–17 Feb), so there is very little for the model to learn this
  pattern from.

Stage 4 was dropped under the always-have-a-baseline rule. Beyond the measured
number there is a structural reason: under MAE the optimal point forecast is the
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
