"""Ladder stage 1 for Task B: multinomial logistic regression.

Mirrors `models/forecast_ridge.py` so the two stage-1 models stay recognisably
the same shape: one-hot the calendar categories, pass booleans through, impute
and scale the numerics, and fit a linear model on top.

`class_weight="balanced"` is not a detail. On the deviating days this
milestone is graded on, the schedule rule already scores Medium 0.000 and
Maximum 0.000; an unweighted model reaches the same macro-F1 by predicting
Light everywhere, which looks like a result and is not one.
"""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ONE_HOT_FEATURES = ("slot", "day_of_week", "tariff_period")
BOOLEAN_FEATURES = ("is_weekend", "is_holiday", "is_winter")

DEFAULT_MAX_ITER = 1000


def _numeric_features(columns: pd.Index) -> list[str]:
    """Everything the one-hot and boolean blocks do not claim."""
    return [
        column
        for column in columns
        if column not in ONE_HOT_FEATURES and column not in BOOLEAN_FEATURES
    ]


class LogRegClassifier:
    """Logistic regression over the Task B feature matrix."""

    def __init__(self, *, seed: int = 42, class_weight: str | None = "balanced") -> None:
        self.seed = seed
        self.class_weight = class_weight
        self.pipeline: Pipeline | None = None

    def _build(self, columns: pd.Index) -> Pipeline:
        present_one_hot = [c for c in ONE_HOT_FEATURES if c in columns]
        present_boolean = [c for c in BOOLEAN_FEATURES if c in columns]
        return Pipeline(
            [
                (
                    "columns",
                    ColumnTransformer(
                        [
                            (
                                "one_hot",
                                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                                present_one_hot,
                            ),
                            ("boolean", "passthrough", present_boolean),
                            (
                                "numeric",
                                Pipeline(
                                    [
                                        ("impute", SimpleImputer(strategy="median")),
                                        ("scale", StandardScaler()),
                                    ]
                                ),
                                _numeric_features(columns),
                            ),
                        ]
                    ),
                ),
                (
                    "model",
                    LogisticRegression(
                        max_iter=DEFAULT_MAX_ITER,
                        class_weight=self.class_weight,
                        random_state=self.seed,
                    ),
                ),
            ]
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        self.pipeline = self._build(X.columns)
        self.pipeline.fit(X, y)

    def _fitted(self) -> Pipeline:
        if self.pipeline is None:
            raise ValueError("model is not fitted; call fit first")
        return self.pipeline

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self._fitted().predict(X))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self._fitted().predict_proba(X), dtype=float)

    @property
    def classes_(self) -> np.ndarray:
        return np.asarray(self._fitted().named_steps["model"].classes_)


def fit_logreg(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    seed: int = 42,
    class_weight: str | None = "balanced",
    schedule_prediction: Any = None,
) -> LogRegClassifier:
    """Fit stage 1. ``schedule_prediction`` is accepted and ignored, so every
    ladder stage shares one call signature."""
    model = LogRegClassifier(seed=seed, class_weight=class_weight)
    model.fit(X, y)
    return model
