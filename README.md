# steel-energy

[![CI](https://github.com/uca-spider/steel-industry-energy/actions/workflows/ci.yml/badge.svg)](https://github.com/uca-spider/steel-industry-energy/actions/workflows/ci.yml)

Day-ahead electricity-consumption forecasting and `Load_Type` classification for the
DAEWOO Steel 2018 dataset (UCI id 851, DOI 10.24432/C52G8C).

> **Status: work in progress — M0 (repository scaffold).** No production code yet.
> See [docs/design.md](docs/design.md) for the full design and
> [docs/plan_m0.md](docs/plan_m0.md) for the current milestone plan.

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

More commands (`uv run steel ingest`, `train`, `evaluate`, `mlflow ui`) arrive in later
milestones. A results table generated from MLflow will be added at M7.

## Development

- Dependencies: `uv` with a committed `uv.lock`.
- Quality gate: `make check` (ruff + mypy + pytest), also enforced in CI.
- Pre-commit hooks: `uv run pre-commit install`, then `uv run pre-commit run --all-files`.

## License

[MIT](LICENSE).

## Dataset citation

V E, S., Shin, C., & Cho, Y. (2021). *Steel Industry Energy Consumption* [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C52G8C
