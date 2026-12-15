"""Tuning searches LightGBM hyper-parameters on the training folds only.

The validation split picks between ladder stages; it must never be visible to
the search, or the stage comparison is scored on data the model already saw.
"""

import pandas as pd
import pytest

from steel_energy.evaluation.backtest import SLOTS_PER_DAY
from steel_energy.models.schedule import build_schedule_table
from steel_energy.models.tuning import MAX_TRIALS, SEARCH_SPACE, tune_lgbm

START = pd.Timestamp("2018-01-01")  # a Monday
TRAIN_DAYS = 75
TOTAL_DAYS = 90


def _usage(day: pd.Timestamp, slot: int) -> float:
    if day.day_name() == "Sunday":
        return 3.0
    return 3.0 if slot < 24 else 55.0 + 0.1 * slot


def _processed(n_days: int = TOTAL_DAYS) -> pd.DataFrame:
    rows = []
    for offset in range(n_days):
        day = START + pd.Timedelta(days=offset)
        for slot in range(SLOTS_PER_DAY):
            rows.append(
                {
                    "timestamp": day + pd.Timedelta(minutes=15 * (slot + 1)),
                    "operational_day": day,
                    "slot": slot,
                    "Usage_kWh": _usage(day, slot),
                    "Lagging_Current_Reactive.Power_kVarh": 2.0,
                    "Leading_Current_Reactive_Power_kVarh": 0.5,
                    "Lagging_Current_Power_Factor": 90.0,
                    "Leading_Current_Power_Factor": 100.0,
                    "Load_Type": "Maximum_Load" if _usage(day, slot) > 10 else "Light_Load",
                }
            )
    return pd.DataFrame(rows)


def _train_days(df: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.DatetimeIndex([START + pd.Timedelta(days=offset) for offset in range(TRAIN_DAYS)])


@pytest.fixture(scope="module")
def calendars() -> tuple[set[pd.Timestamp], pd.DataFrame]:
    df = _processed()
    return set(), build_schedule_table(df)


def test_max_trials_matches_the_design_budget() -> None:
    assert MAX_TRIALS == 50


def test_tuning_returns_params_inside_the_search_space(
    calendars: tuple[set[pd.Timestamp], pd.DataFrame],
) -> None:
    holidays, schedule_table = calendars
    df = _processed()

    params, score = tune_lgbm(
        df, _train_days(df), holidays=holidays, schedule_table=schedule_table, n_trials=3
    )

    assert set(params) == set(SEARCH_SPACE)
    for name, value in params.items():
        bounds = SEARCH_SPACE[name]
        assert bounds.low <= float(value) <= bounds.high
        if bounds.integer:
            assert isinstance(value, int)
    assert score >= 0.0


def test_tuning_is_reproducible_for_a_seed(
    calendars: tuple[set[pd.Timestamp], pd.DataFrame],
) -> None:
    holidays, schedule_table = calendars
    df = _processed()
    days = _train_days(df)
    kwargs = {"holidays": holidays, "schedule_table": schedule_table, "n_trials": 3, "seed": 42}

    first_params, first_score = tune_lgbm(df, days, **kwargs)  # type: ignore[arg-type]
    second_params, second_score = tune_lgbm(df, days, **kwargs)  # type: ignore[arg-type]

    assert first_params == second_params
    assert first_score == pytest.approx(second_score)


def test_tuning_never_touches_validation_days(
    calendars: tuple[set[pd.Timestamp], pd.DataFrame],
) -> None:
    holidays, schedule_table = calendars
    clean = _processed()
    days = _train_days(clean)

    poisoned = clean.copy()
    after_training = poisoned["operational_day"] >= days[-1] + pd.Timedelta(days=1)
    poisoned.loc[after_training, "Usage_kWh"] = 1e9

    kwargs = {"holidays": holidays, "schedule_table": schedule_table, "n_trials": 3, "seed": 42}
    _, clean_score = tune_lgbm(clean, days, **kwargs)  # type: ignore[arg-type]
    _, poisoned_score = tune_lgbm(poisoned, days, **kwargs)  # type: ignore[arg-type]

    assert poisoned_score == pytest.approx(clean_score)


def test_every_trial_reaches_the_logger(
    calendars: tuple[set[pd.Timestamp], pd.DataFrame],
) -> None:
    holidays, schedule_table = calendars
    df = _processed()
    seen: list[tuple[int, float]] = []

    tune_lgbm(
        df,
        _train_days(df),
        holidays=holidays,
        schedule_table=schedule_table,
        n_trials=3,
        on_trial=lambda number, params, score: seen.append((number, score)),
    )

    assert [number for number, _ in seen] == [0, 1, 2]
