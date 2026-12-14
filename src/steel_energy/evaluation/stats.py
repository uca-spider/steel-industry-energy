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

    differential = loss_a - loss_b
    n = differential.size
    mean = float(np.mean(differential))
    variance = float(np.var(differential, ddof=1)) if n > 1 else 0.0

    if variance == 0.0:
        if mean == 0.0:
            return 0.0, 1.0
        return math.copysign(math.inf, mean), 0.0

    statistic = mean / math.sqrt(variance / n)
    p_value = float(2 * stats.norm.sf(abs(statistic)))
    return statistic, p_value
