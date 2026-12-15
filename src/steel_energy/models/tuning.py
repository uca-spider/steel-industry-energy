"""Optuna search over LightGBM hyper-parameters, scored on expanding CV folds.

The search sees training days only. Validation is reserved for choosing between
ladder stages (CLAUDE.md rule #3); tuning against it would score every stage on
data its own search had already optimised for.

The feature matrix is built once for every candidate day and then sliced per
fold, because rebuilding it inside the trial loop would dominate the runtime.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import optuna
import pandas as pd
from optuna.samplers import TPESampler

from steel_energy.evaluation.metrics import mae
from steel_energy.evaluation.splits import expanding_cv_folds
from steel_energy.features.build import INDEX_NAMES, build_training_matrix
from steel_energy.models.forecast_lgbm import fit_lgbm

MAX_TRIALS = 50
"""design.md: at most 50 trials per model."""

DAY_LEVEL = INDEX_NAMES[0]

TrialLogger = Callable[[int, dict[str, Any], float], None]


@dataclass(frozen=True)
class Range:
    """One tunable parameter's bounds."""

    low: float
    high: float
    log: bool = False
    integer: bool = False


SEARCH_SPACE: dict[str, Range] = {
    "learning_rate": Range(0.01, 0.2, log=True),
    "num_leaves": Range(15, 255, integer=True),
    "min_child_samples": Range(5, 100, integer=True),
    "feature_fraction": Range(0.5, 1.0),
    "lambda_l2": Range(1e-3, 10.0, log=True),
}


def suggest_params(trial: optuna.Trial) -> dict[str, Any]:
    """Draw one candidate from :data:`SEARCH_SPACE`."""
    params: dict[str, Any] = {}
    for name, bounds in SEARCH_SPACE.items():
        if bounds.integer:
            params[name] = trial.suggest_int(name, int(bounds.low), int(bounds.high))
        else:
            params[name] = trial.suggest_float(name, bounds.low, bounds.high, log=bounds.log)
    return params


def _slice(frame: pd.DataFrame | pd.Series, days: Iterable[pd.Timestamp]) -> Any:
    wanted = frame.index.get_level_values(DAY_LEVEL).isin(list(days))
    return frame[wanted]


def tune_lgbm(
    df: pd.DataFrame,
    train_days: pd.DatetimeIndex,
    *,
    holidays: set[pd.Timestamp],
    schedule_table: pd.DataFrame,
    n_trials: int = MAX_TRIALS,
    seed: int = 42,
    on_trial: TrialLogger | None = None,
) -> tuple[dict[str, Any], float]:
    """Return the best LightGBM params and their mean MAE across the CV folds."""
    features, targets = build_training_matrix(
        df, train_days, holidays=holidays, schedule_table=schedule_table
    )
    folds = expanding_cv_folds(train_days)

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial)
        scores = []
        for fit_days, score_days in folds:
            model = fit_lgbm(
                _slice(features, fit_days), _slice(targets, fit_days), params=params, seed=seed
            )
            X_score = _slice(features, score_days)
            scores.append(mae(_slice(targets, score_days), model.predict(X_score)))
        score = float(sum(scores) / len(scores))
        if on_trial is not None:
            on_trial(trial.number, params, score)
        return score

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return dict(study.best_params), float(study.best_value)
