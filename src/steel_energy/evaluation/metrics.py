"""Forecast and classification metrics.

MAPE is deliberately absent: night-time consumption is ~3 kWh per 15 minutes,
so percentage errors explode without meaning (design.md).
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from steel_energy.data.schema import LOAD_TYPES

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
    """Macro-averaged F1 over the schema's fixed class set.

    The label set is pinned so two models scored on the same rows always share
    a denominator; letting sklearn infer it would penalise whichever model
    happens to emit a class the other never predicts.
    """
    return float(
        f1_score(y_true, y_pred, labels=list(LOAD_TYPES), average="macro", zero_division=0)
    )


def encode_labels(values: ArrayLike) -> np.ndarray:
    """Map class labels to their index in :data:`LOAD_TYPES`."""
    lookup = {label: index for index, label in enumerate(LOAD_TYPES)}
    return np.array([lookup[str(value)] for value in np.asarray(values)], dtype=np.int64)


def macro_f1_encoded(true_codes: np.ndarray, pred_codes: np.ndarray) -> float:
    """Macro-F1 over integer-encoded labels, without sklearn's overhead.

    Equivalent to :func:`macro_f1` on the decoded labels (pinned by test), but
    fast enough to call thousands of times inside a bootstrap loop.
    """
    n = len(LOAD_TYPES)
    pairs = np.asarray(true_codes, dtype=np.int64) * n + np.asarray(pred_codes, dtype=np.int64)
    confusion = np.bincount(pairs, minlength=n * n).reshape(n, n)

    true_positive = np.diag(confusion).astype(float)
    predicted = confusion.sum(axis=0).astype(float)
    actual = confusion.sum(axis=1).astype(float)

    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(predicted + actual > 0, 2 * true_positive / (predicted + actual), 0.0)
    return float(f1.mean())


def per_class_f1(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float]:
    """F1 per class, keyed by class label, over the schema's fixed class set."""
    labels = list(LOAD_TYPES)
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
