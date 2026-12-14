"""Forecast and classification metrics.

MAPE is deliberately absent: night-time consumption is ~3 kWh per 15 minutes,
so percentage errors explode without meaning (design.md).
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ArrayLike = Sequence[Any] | np.ndarray | pd.Series


def _as_float_array(values: ArrayLike) -> np.ndarray:
    return np.asarray(values, dtype=float)


def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean absolute error."""
    return float(np.mean(np.abs(_as_float_array(y_true) - _as_float_array(y_pred))))


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Root mean squared error."""
    return float(np.sqrt(np.mean((_as_float_array(y_true) - _as_float_array(y_pred)) ** 2)))


def wape(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Weighted absolute percentage error: ``sum|e| / sum|y|``."""
    true = _as_float_array(y_true)
    return float(np.sum(np.abs(true - _as_float_array(y_pred))) / np.sum(np.abs(true)))


def daily_total_mae(operational_day: ArrayLike, y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """MAE between per-day totals, the metric a planner reads."""
    frame = pd.DataFrame(
        {
            "day": np.asarray(operational_day),
            "y_true": _as_float_array(y_true),
            "y_pred": _as_float_array(y_pred),
        }
    )
    totals = frame.groupby("day")[["y_true", "y_pred"]].sum()
    return float(np.mean(np.abs(totals["y_true"] - totals["y_pred"])))


def interval_coverage(y_true: ArrayLike, lower: ArrayLike, upper: ArrayLike) -> float:
    """Fraction of actuals falling inside ``[lower, upper]``."""
    true = _as_float_array(y_true)
    inside = (true >= _as_float_array(lower)) & (true <= _as_float_array(upper))
    return float(np.mean(inside))


def accuracy(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Plain accuracy."""
    return float(accuracy_score(y_true, y_pred))


def macro_f1(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Macro-averaged F1 across the classes present in ``y_true``/``y_pred``."""
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def per_class_f1(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float]:
    """F1 per class, keyed by class label."""
    labels = sorted(set(np.asarray(y_true).tolist()) | set(np.asarray(y_pred).tolist()))
    scores = f1_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
    return {str(label): float(score) for label, score in zip(labels, scores, strict=True)}


def macro_f1_on_subset(y_true: ArrayLike, y_pred: ArrayLike, mask: ArrayLike) -> float:
    """Macro-F1 restricted to ``mask`` — the deviating-day score.

    Returns NaN when ``mask`` selects nothing: a baseline with no deviating
    days has an undefined deviating-day score, not a perfect one.
    """
    selector = np.asarray(mask, dtype=bool)
    if not selector.any():
        return float("nan")
    true = np.asarray(y_true)[selector]
    pred = np.asarray(y_pred)[selector]
    return macro_f1(true, pred)
