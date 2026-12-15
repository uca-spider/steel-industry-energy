"""Ladder stage 1: Ridge regression on one-hot calendar features.

The simplest thing that could work, and the bar stage 2 has to clear. Ridge
cannot consume NaN, so the imputer lives here rather than in the feature
builder: LightGBM reads missing lags as information, and imputing them
upstream would throw that away for the three stages that follow.

The imputer is part of the fitted pipeline, so the median comes from the
training split and is reused at predict time. Recomputing it per batch would
make a forecast depend on which other days were scored alongside it.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from steel_energy.features.build import FEATURE_COLUMNS

DEFAULT_ALPHA = 1.0

#: Treated as unordered categories rather than numbers: slot 95 is not
#: "larger" than slot 0, it is a different time of day.
ONE_HOT_FEATURES = ("slot", "day_of_week", "tariff_period")

BOOLEAN_FEATURES = ("is_weekend", "is_holiday", "is_winter")

NUMERIC_FEATURES = tuple(
    column
    for column in FEATURE_COLUMNS
    if column not in ONE_HOT_FEATURES and column not in BOOLEAN_FEATURES
)


class RidgeForecaster:
    """Ridge over one-hot calendar features plus imputed numeric features."""

    def __init__(self, *, alpha: float = DEFAULT_ALPHA) -> None:
        self.pipeline = Pipeline(
            [
                (
                    "prepare",
                    ColumnTransformer(
                        [
                            (
                                "one_hot",
                                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                                list(ONE_HOT_FEATURES),
                            ),
                            ("boolean", "passthrough", list(BOOLEAN_FEATURES)),
                            (
                                "numeric",
                                Pipeline(
                                    [
                                        ("impute", SimpleImputer(strategy="median")),
                                        ("scale", StandardScaler()),
                                    ]
                                ),
                                list(NUMERIC_FEATURES),
                            ),
                        ]
                    ),
                ),
                ("ridge", Ridge(alpha=alpha)),
            ]
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        self.pipeline.fit(X, y)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.pipeline.predict(X), dtype=float)


def fit_ridge(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    alpha: float = DEFAULT_ALPHA,
    seed: int = 42,
) -> RidgeForecaster:
    """Fit stage 1. ``seed`` is accepted for a uniform ladder signature; Ridge
    has a closed-form solution and is deterministic without it."""
    model = RidgeForecaster(alpha=alpha)
    model.fit(X, y)
    return model
