import math

import numpy as np
import pytest

from steel_energy.evaluation.stats import (
    block_bootstrap_ci,
    block_bootstrap_ci_rows,
    diebold_mariano,
)


def _day_values() -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.normal(loc=10.0, scale=2.0, size=30)


def test_block_bootstrap_is_deterministic() -> None:
    values = _day_values()
    first = block_bootstrap_ci(values, seed=42)
    second = block_bootstrap_ci(values, seed=42)
    assert first == second


def test_block_bootstrap_brackets_the_mean() -> None:
    values = _day_values()
    low, high = block_bootstrap_ci(values, seed=42)
    assert low < float(np.mean(values)) < high


def test_diebold_mariano_detects_a_clear_winner() -> None:
    rng = np.random.default_rng(11)
    errors_a = rng.uniform(0.5, 1.5, size=40)
    errors_b = errors_a * 2.0
    statistic, p_value = diebold_mariano(errors_a, errors_b)
    assert statistic < 0
    assert p_value < 0.05


def test_diebold_mariano_sees_no_difference_for_identical_errors() -> None:
    errors = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    statistic, p_value = diebold_mariano(errors, errors)
    assert statistic == pytest.approx(0.0)
    assert p_value > 0.9


def test_diebold_mariano_is_undefined_for_a_single_day() -> None:
    """One observation cannot support a p-value (review finding 6)."""
    statistic, p_value = diebold_mariano(np.array([1.0]), np.array([2.0]))

    assert math.isnan(statistic)
    assert math.isnan(p_value)


def test_diebold_mariano_rejects_nan_inputs() -> None:
    with pytest.raises(ValueError, match="NaN"):
        diebold_mariano(np.array([1.0, np.nan, 3.0]), np.array([2.0, 2.0, 2.0]))


def test_block_bootstrap_rows_brackets_a_pooled_statistic() -> None:
    """Resampling whole days, then recomputing a statistic over their rows.

    Needed for statistics that are not an average of per-day values -- a
    pooled macro-F1 is not the mean of daily macro-F1s.
    """
    day_ids = np.repeat(np.arange(20), 5)
    values = np.repeat(np.arange(20, dtype=float), 5)

    low, high = block_bootstrap_ci_rows(day_ids, lambda rows: float(values[rows].mean()))

    assert low < values.mean() < high


def test_block_bootstrap_rows_is_deterministic() -> None:
    day_ids = np.repeat(np.arange(10), 3)
    values = np.arange(30, dtype=float)
    statistic = lambda rows: float(values[rows].mean())  # noqa: E731

    assert block_bootstrap_ci_rows(day_ids, statistic) == block_bootstrap_ci_rows(
        day_ids, statistic
    )
