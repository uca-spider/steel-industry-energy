"""Ladder stage 1 for Task B.

The decisive property here is class weighting. On deviating rows the schedule
rule already scores Medium 0.000 and Maximum 0.000, so an unweighted model can
reach the baseline's macro-F1 by predicting Light everywhere and learning
nothing (plan_m4 Review Focus #3).
"""

import numpy as np
import pandas as pd

from steel_energy.data.schema import LOAD_TYPES
from steel_energy.evaluation.backtest import SLOTS_PER_DAY
from steel_energy.features.classify import build_classify_matrix
from steel_energy.models.classify_logreg import fit_logreg
from steel_energy.models.schedule import build_schedule_table

START = pd.Timestamp("2018-03-05")  # a Monday


def _frame(n_days: int = 21, *, light_share: float = 0.0) -> pd.DataFrame:
    """``light_share`` of 0 gives the natural mix; 0.85 gives a skewed one."""
    rows = []
    for offset in range(n_days):
        day = START + pd.Timedelta(days=offset)
        for slot in range(SLOTS_PER_DAY):
            if light_share:
                label = "Light_Load" if slot < int(SLOTS_PER_DAY * light_share) else "Maximum_Load"
            elif slot < 32:
                label = "Light_Load"
            elif slot < 64:
                label = "Medium_Load"
            else:
                label = "Maximum_Load"
            usage = {"Light_Load": 3.0, "Medium_Load": 30.0, "Maximum_Load": 70.0}[label]
            rows.append(
                {
                    "timestamp": day + pd.Timedelta(minutes=15 * (slot + 1)),
                    "operational_day": day,
                    "slot": slot,
                    "NSM": slot * 900,
                    "Usage_kWh": usage,
                    "CO2(tCO2)": usage * 0.0004,
                    "Lagging_Current_Reactive.Power_kVarh": 2.0 + slot,
                    "Leading_Current_Reactive_Power_kVarh": 0.5,
                    "Lagging_Current_Power_Factor": 70.0,
                    "Leading_Current_Power_Factor": 100.0,
                    "Load_Type": label,
                }
            )
    return pd.DataFrame(rows)


def _matrix(df: pd.DataFrame, variant: str = "B2") -> tuple[pd.DataFrame, pd.Series]:
    return build_classify_matrix(
        df,
        holidays=set(),
        schedule_table=build_schedule_table(df),
        variant="B1" if variant == "B1" else "B2",
    )


def test_predictions_are_valid_load_types() -> None:
    X, y = _matrix(_frame())

    predicted = fit_logreg(X, y).predict(X)

    assert set(np.unique(predicted)) <= set(LOAD_TYPES)


def _imbalanced_frame(n_days: int = 21, minority_rate: float = 0.08) -> pd.DataFrame:
    """7-8% Maximum_Load, assigned with no signal any feature can find.

    With nothing to separate on, an unweighted model minimises loss by calling
    everything Light -- the exact failure the gate is exposed to.
    """
    rng = np.random.default_rng(42)
    rows = []
    for offset in range(n_days):
        day = START + pd.Timedelta(days=offset)
        for slot in range(SLOTS_PER_DAY):
            label = "Maximum_Load" if rng.random() < minority_rate else "Light_Load"
            usage = 70.0 if label == "Maximum_Load" else 3.0
            rows.append(
                {
                    "timestamp": day + pd.Timedelta(minutes=15 * (slot + 1)),
                    "operational_day": day,
                    "slot": slot,
                    "NSM": slot * 900,
                    "Usage_kWh": usage,
                    "CO2(tCO2)": usage * 0.0004,
                    "Lagging_Current_Reactive.Power_kVarh": 2.0 + slot,
                    "Leading_Current_Reactive_Power_kVarh": 0.5,
                    "Lagging_Current_Power_Factor": 70.0,
                    "Leading_Current_Power_Factor": 100.0,
                    "Load_Type": label,
                }
            )
    return pd.DataFrame(rows)


def test_balanced_weighting_keeps_the_minority_class_alive() -> None:
    """Review Focus #3, measured where it bites: minority recall.

    Asserting "predicts >= 2 distinct classes" does not work -- an unweighted
    model clears that on a handful of overfitted slots while recalling 4% of
    the minority. Recall separates them: 0.72 balanced against 0.04 unweighted.
    """
    X, y = _matrix(_imbalanced_frame())

    predicted = fit_logreg(X, y).predict(X)

    minority = y.to_numpy() == "Maximum_Load"
    recall = (predicted[minority] == "Maximum_Load").mean()
    assert recall >= 0.5


def test_imputation_is_fitted_on_training_only() -> None:
    """A one-row serving batch with a NaN must not refit the median on itself."""
    X, y = _matrix(_frame())
    model = fit_logreg(X, y)

    single = X.iloc[[0]].copy()
    single.loc[single.index[0], "nsm"] = np.nan
    predicted = model.predict(single)

    assert len(predicted) == 1
    assert predicted[0] in LOAD_TYPES


def test_probabilities_sum_to_one_per_row() -> None:
    X, y = _matrix(_frame())

    proba = fit_logreg(X, y).predict_proba(X)

    assert proba.shape == (len(X), len(LOAD_TYPES))
    assert np.allclose(proba.sum(axis=1), 1.0)
