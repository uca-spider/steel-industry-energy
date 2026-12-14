"""Statistical comparison: day-block bootstrap intervals and Diebold-Mariano.

Blocks are whole days, so daily autocorrelation inside a day is preserved
rather than broken up by resampling individual intervals (design.md).
"""

import math
from collections.abc import Callable

import numpy as np
from scipy import stats


def block_bootstrap_ci(
    day_values: np.ndarray,
    statistic: Callable[[np.ndarray], float] = np.mean,
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile confidence interval, resampling whole days with replacement."""
    values = np.asarray(day_values, dtype=float)
    if values.size == 0:
        raise ValueError("day_values is empty")

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, values.size, size=(n_resamples, values.size))
    estimates = np.array([float(statistic(values[idx])) for idx in draws])
    low, high = np.quantile(estimates, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def block_bootstrap_ci_rows(
    day_ids: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile CI for a statistic pooled over rows, resampling whole days.

    ``day_ids`` gives each row's day. Days are drawn with replacement and
    ``statistic`` is called with the resulting row positions, so statistics
    that are not an average of per-day values -- a pooled macro-F1, say --
    still get an interval around the number actually reported.
    """
    ids = np.asarray(day_ids)
    if ids.size == 0:
        raise ValueError("day_ids is empty")

    unique_days, inverse = np.unique(ids, return_inverse=True)
    rows_by_day = [np.flatnonzero(inverse == index) for index in range(unique_days.size)]

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, unique_days.size, size=(n_resamples, unique_days.size))
    estimates = np.array(
        [float(statistic(np.concatenate([rows_by_day[day] for day in draw]))) for draw in draws]
    )
    low, high = np.quantile(estimates, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def diebold_mariano(
    errors_a: np.ndarray,
    errors_b: np.ndarray,
    *,
    power: int = 1,
) -> tuple[float, float]:
    """Diebold-Mariano test on per-day loss differentials.

    Returns ``(statistic, p_value)``. A negative statistic means model A has
    the smaller loss. Uses a normal reference; with 30+ daily observations
    that is adequate, and the test only ever compares models.
    """
    loss_a = np.abs(np.asarray(errors_a, dtype=float)) ** power
    loss_b = np.abs(np.asarray(errors_b, dtype=float)) ** power
    if loss_a.shape != loss_b.shape:
        raise ValueError("error arrays must have the same shape")

    if np.isnan(loss_a).any() or np.isnan(loss_b).any():
        raise ValueError("error arrays must not contain NaN")

    differential = loss_a - loss_b
    n = differential.size
    if n < 2:
        # A single day carries no dispersion, so no p-value can be defended.
        return float("nan"), float("nan")

    mean = float(np.mean(differential))
    variance = float(np.var(differential, ddof=1))

    if variance == 0.0:
        if mean == 0.0:
            return 0.0, 1.0
        return math.copysign(math.inf, mean), 0.0

    statistic = mean / math.sqrt(variance / n)
    p_value = float(2 * stats.norm.sf(abs(statistic)))
    return statistic, p_value
