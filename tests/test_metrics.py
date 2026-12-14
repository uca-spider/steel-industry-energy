import math

import numpy as np
import pytest

from steel_energy.data.schema import LOAD_TYPES
from steel_energy.evaluation.metrics import (
    accuracy,
    daily_total_mae,
    interval_coverage,
    macro_f1,
    macro_f1_encoded,
    macro_f1_on_subset,
    mae,
    per_class_f1,
    rmse,
    wape,
)


def test_mae_rmse_wape_on_known_values() -> None:
    y_true = np.array([10.0, 20.0, 30.0])
    y_pred = np.array([12.0, 18.0, 33.0])
    assert mae(y_true, y_pred) == pytest.approx(7 / 3)
    assert rmse(y_true, y_pred) == pytest.approx(math.sqrt(17 / 3))
    assert wape(y_true, y_pred) == pytest.approx(7 / 60)


def test_daily_total_mae() -> None:
    days = np.array(
        ["2018-01-01", "2018-01-01", "2018-01-02", "2018-01-02"], dtype="datetime64[ns]"
    )
    y_true = np.array([10.0, 10.0, 5.0, 5.0])
    y_pred = np.array([12.0, 13.0, 11.0, 0.0])
    assert daily_total_mae(days, y_true, y_pred) == pytest.approx(3.0)


def test_interval_coverage() -> None:
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    lower = np.array([0.0, 0.0, 0.0, 10.0])
    upper = np.array([5.0, 5.0, 5.0, 20.0])
    assert interval_coverage(y_true, lower, upper) == pytest.approx(0.75)


def test_macro_f1_and_accuracy_on_known_confusion() -> None:
    y_true = ["Light_Load", "Light_Load", "Medium_Load", "Maximum_Load"]
    y_pred = ["Light_Load", "Medium_Load", "Medium_Load", "Maximum_Load"]
    assert macro_f1(y_true, y_pred) == pytest.approx(7 / 9)
    assert accuracy(y_true, y_pred) == pytest.approx(0.75)


def test_per_class_f1_keys_and_values() -> None:
    y_true = ["Light_Load", "Light_Load", "Medium_Load", "Maximum_Load"]
    y_pred = ["Light_Load", "Medium_Load", "Medium_Load", "Maximum_Load"]
    scores = per_class_f1(y_true, y_pred)
    assert set(scores) == {"Light_Load", "Medium_Load", "Maximum_Load"}
    assert scores["Light_Load"] == pytest.approx(2 / 3)
    assert scores["Maximum_Load"] == pytest.approx(1.0)


def test_macro_f1_on_subset_ignores_unmasked_rows() -> None:
    y_true = ["Light_Load", "Medium_Load", "Maximum_Load"] * 2
    y_pred = [
        "Light_Load",
        "Medium_Load",
        "Maximum_Load",
        "Light_Load",
        "Medium_Load",
        "Light_Load",
    ]
    mask = np.array([False, False, False, True, True, True])
    assert macro_f1_on_subset(y_true, y_pred, mask) == pytest.approx(5 / 9)
    assert macro_f1(y_true, y_pred) == pytest.approx(0.8222222222222222)


def test_macro_f1_on_subset_is_nan_when_nothing_is_masked() -> None:
    """A baseline that never deviates leaves the subset empty, not broken."""
    y_true = ["Light_Load", "Medium_Load"]
    y_pred = ["Light_Load", "Medium_Load"]
    mask = np.array([False, False])

    assert np.isnan(macro_f1_on_subset(y_true, y_pred, mask))


def test_macro_f1_averages_over_the_fixed_label_set() -> None:
    """The denominator is the schema's three classes, not whatever appeared.

    Two models scored on the same rows must share a denominator, or a model
    that emits an extra class is penalised for it (review finding 5).
    """
    y_true = ["Light_Load", "Maximum_Load"]
    conservative = ["Light_Load", "Maximum_Load"]
    extra_class = ["Light_Load", "Medium_Load"]

    assert macro_f1(y_true, conservative) == pytest.approx(2 / 3)
    assert set(per_class_f1(y_true, extra_class)) == set(LOAD_TYPES)


def test_macro_f1_encoded_agrees_with_the_sklearn_version() -> None:
    """The fast path used inside the bootstrap must match the reported metric."""
    rng = np.random.default_rng(42)
    for _ in range(25):
        true_codes = rng.integers(0, len(LOAD_TYPES), size=200)
        pred_codes = rng.integers(0, len(LOAD_TYPES), size=200)
        labels = np.array(LOAD_TYPES)

        assert macro_f1_encoded(true_codes, pred_codes) == pytest.approx(
            macro_f1(labels[true_codes], labels[pred_codes])
        )


def test_macro_f1_encoded_handles_a_class_nobody_predicts() -> None:
    true_codes = np.array([0, 0, 1, 1])
    pred_codes = np.array([0, 0, 1, 1])

    assert macro_f1_encoded(true_codes, pred_codes) == pytest.approx(2 / 3)
