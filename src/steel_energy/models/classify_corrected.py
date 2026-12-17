"""Ladder stage 3 for Task B: the schedule rule, corrected where it fails.

design.md's stage 3. The calendar rule already reaches macro-F1 0.938 overall
and 0.196 on the days it gets wrong, so the useful move is not to replace it
but to detect the days it will miss and overrule it only there.

Two models:

* a **day-level detector** -- does this day deviate from the schedule? -- trained
  on the mask the rule's own mistakes define;
* a **corrector**, the stage-2 classifier, trained on deviating training rows
  only, so its capacity goes entirely to the hard cases.

The detector's decision is taken once per day and applied to all 96 slots. A
half-corrected day would be incoherent: deviation is a property of the day.
"""

from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from steel_energy.models.classify_lgbm import (
    CATEGORICAL_FEATURES,
    LgbmClassifier,
    _as_model_frame,
)

DETECTION_THRESHOLD = 0.5

DETECTOR_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "class_weight": "balanced",
    "verbose": -1,
}


def deviating_day_labels(
    y: pd.Series,
    schedule_prediction: pd.Series,
    operational_day: pd.Series,
) -> "pd.Series[bool]":
    """True for every row of a day the schedule rule gets wrong at least once."""
    wrong = y.to_numpy() != schedule_prediction.to_numpy()
    per_day = pd.Series(wrong, index=y.index).groupby(operational_day).transform("any")
    return per_day.astype(bool)


class CorrectedClassifier:
    """Schedule rule plus a learned override on days predicted to deviate."""

    def __init__(self, *, params: dict[str, Any] | None = None, seed: int = 42) -> None:
        self.seed = seed
        self.detector = LGBMClassifier(**DETECTOR_PARAMS, random_state=seed)
        self.corrector = LgbmClassifier(params=params, seed=seed)

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        *,
        operational_day: pd.Series,
        schedule_prediction: pd.Series,
    ) -> None:
        labels = deviating_day_labels(y, schedule_prediction, operational_day)
        if not labels.any():
            raise ValueError(
                "training data contains no deviating day: the schedule rule is never "
                "wrong here, so there is nothing for stage 3 to correct"
            )

        present = [c for c in CATEGORICAL_FEATURES if c in X.columns]
        self.detector.fit(_as_model_frame(X), labels.astype(int), categorical_feature=present)

        deviating = labels.to_numpy()
        self.corrector.fit(X[deviating], y[deviating])

    def predict_deviating_day(self, X: pd.DataFrame, *, operational_day: pd.Series) -> np.ndarray:
        """One boolean per row, constant within each operational day."""
        raw = np.asarray(self.detector.predict_proba(_as_model_frame(X)), dtype=float)[:, 1]
        per_day = pd.Series(raw, index=X.index).groupby(operational_day).transform("mean")
        return np.asarray(per_day >= DETECTION_THRESHOLD)

    def predict(
        self,
        X: pd.DataFrame,
        *,
        operational_day: pd.Series,
        schedule_prediction: pd.Series,
    ) -> np.ndarray:
        deviating = self.predict_deviating_day(X, operational_day=operational_day)
        output = schedule_prediction.to_numpy().astype(object).copy()
        if deviating.any():
            output[deviating] = self.corrector.predict(X[deviating])
        return np.asarray(output)


def fit_corrected(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    operational_day: pd.Series,
    schedule_prediction: pd.Series,
    params: dict[str, Any] | None = None,
    seed: int = 42,
) -> CorrectedClassifier:
    """Fit stage 3."""
    model = CorrectedClassifier(params=params, seed=seed)
    model.fit(X, y, operational_day=operational_day, schedule_prediction=schedule_prediction)
    return model
