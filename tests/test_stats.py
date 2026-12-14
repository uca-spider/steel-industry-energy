import numpy as np
import pytest

from steel_energy.evaluation.stats import block_bootstrap_ci, diebold_mariano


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
