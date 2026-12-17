"""Ladder stage 2 for Task B: LightGBM.

The stage only earns its place if it can learn a day whose labels contradict
the tariff schedule -- that is the whole point of the M4 gate.
"""

import numpy as np
import pandas as pd
import pytest

from steel_energy.data.schema import LOAD_TYPES
from steel_energy.evaluation.backtest import SLOTS_PER_DAY
from steel_energy.evaluation.metrics import macro_f1
from steel_energy.features.classify import build_classify_matrix
from steel_energy.models.baselines_classify import schedule_rule_with_holidays
from steel_energy.models.classify_lgbm import fit_lgbm_classifier
from steel_energy.models.schedule import build_schedule_table

START = pd.Timestamp("2018-03-05")  # a Monday
DEVIATING_WEEKDAY = 4  # every Friday breaks the schedule in the fixture


def _label(slot: int, deviating: bool) -> str:
    if deviating:
        # The plant idles all day: the schedule says otherwise.
        return "Light_Load"
    if slot < 32:
        return "Light_Load"
    return "Medium_Load" if slot < 64 else "Maximum_Load"


def _frame(n_days: int = 35, *, with_deviating: bool = True) -> pd.DataFrame:
    rows = []
    for offset in range(n_days):
        day = START + pd.Timedelta(days=offset)
        deviating = with_deviating and day.day_of_week == DEVIATING_WEEKDAY
        for slot in range(SLOTS_PER_DAY):
            label = _label(slot, deviating)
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


@pytest.fixture(scope="module")
def fixture() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    df = _frame()
    table = build_schedule_table(_frame(with_deviating=False))
    X, y = build_classify_matrix(df, holidays=set(), schedule_table=table, variant="B2")
    return df, X, y


def test_predictions_are_valid_load_types(
    fixture: tuple[pd.DataFrame, pd.DataFrame, pd.Series],
) -> None:
    _, X, y = fixture

    predicted = fit_lgbm_classifier(X, y).predict(X)

    assert set(np.unique(predicted)) <= set(LOAD_TYPES)


def test_a_single_row_frame_predicts(
    fixture: tuple[pd.DataFrame, pd.DataFrame, pd.Series],
) -> None:
    """Serving shape. The M3 two-stage model broke on exactly this."""
    _, X, y = fixture
    model = fit_lgbm_classifier(X, y)

    predicted = model.predict(X.iloc[[0]])

    assert len(predicted) == 1
    assert predicted[0] in LOAD_TYPES


def test_probabilities_have_one_column_per_class(
    fixture: tuple[pd.DataFrame, pd.DataFrame, pd.Series],
) -> None:
    _, X, y = fixture

    proba = fit_lgbm_classifier(X, y).predict_proba(X)

    assert proba.shape == (len(X), len(LOAD_TYPES))
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_it_beats_the_schedule_rule_on_a_frame_with_a_deviating_day(
    fixture: tuple[pd.DataFrame, pd.DataFrame, pd.Series],
) -> None:
    df, X, y = fixture
    table = build_schedule_table(_frame(with_deviating=False))

    model_pred = fit_lgbm_classifier(X, y).predict(X)
    rule_pred = schedule_rule_with_holidays(df, table, set())

    deviating = df["operational_day"].dt.day_of_week == DEVIATING_WEEKDAY
    model_f1 = macro_f1(y[deviating], model_pred[deviating.to_numpy()])
    rule_f1 = macro_f1(y[deviating], rule_pred[deviating])

    assert model_f1 > rule_f1
