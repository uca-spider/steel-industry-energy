"""Feature-group ablation, required by design.md so each group's contribution shows."""

import json
from pathlib import Path

import pandas as pd
import pytest

from steel_energy.evaluation.ablation import FEATURE_GROUPS, ablate, write_ablation
from steel_energy.evaluation.backtest import SLOTS_PER_DAY
from steel_energy.features.classify import build_classify_matrix
from steel_energy.models.schedule import build_schedule_table

START = pd.Timestamp("2018-03-05")


def _frame(n_days: int = 28) -> pd.DataFrame:
    rows = []
    for offset in range(n_days):
        day = START + pd.Timedelta(days=offset)
        for slot in range(SLOTS_PER_DAY):
            if slot < 32:
                label = "Light_Load"
            elif slot < 64:
                label = "Medium_Load"
            else:
                label = "Maximum_Load"
            rows.append(
                {
                    "timestamp": day + pd.Timedelta(minutes=15 * (slot + 1)),
                    "operational_day": day,
                    "slot": slot,
                    "NSM": slot * 900,
                    # Every electrical column is flat on purpose: the label is then a
                    # pure function of `slot`, so the calendar block is the only group
                    # that can carry it and a drop of it must show up as a loss.
                    "Usage_kWh": 30.0,
                    "CO2(tCO2)": 0.012,
                    "Lagging_Current_Reactive.Power_kVarh": 2.0,
                    "Leading_Current_Reactive_Power_kVarh": 0.5,
                    "Lagging_Current_Power_Factor": 70.0,
                    "Leading_Current_Power_Factor": 100.0,
                    "Load_Type": label,
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def split() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    df = _frame()
    X, y = build_classify_matrix(
        df, holidays=set(), schedule_table=build_schedule_table(df), variant="B1"
    )
    cut = len(df) - SLOTS_PER_DAY * 7
    return X.iloc[:cut], y.iloc[:cut], X.iloc[cut:], y.iloc[cut:]


def test_every_group_plus_full_has_a_row(
    split: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series],
) -> None:
    result = ablate(*split)

    assert set(result["group"]) == set(FEATURE_GROUPS) | {"full"}


def test_the_full_row_has_zero_delta(
    split: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series],
) -> None:
    result = ablate(*split).set_index("group")

    assert result.loc["full", "delta_vs_full"] == pytest.approx(0.0)


def test_dropping_a_decisive_group_shows_a_negative_delta(
    split: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series],
) -> None:
    """The label is a pure function of slot, so dropping calendar must hurt."""
    result = ablate(*split).set_index("group")

    assert (result.loc[["calendar"], "delta_vs_full"] < 0.0).all()


def test_write_ablation_freezes_the_table(
    split: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series], tmp_path: Path
) -> None:
    path = write_ablation(ablate(*split), tmp_path / "ablation.json")

    records = json.loads(path.read_text(encoding="utf-8"))
    assert {record["group"] for record in records} == set(FEATURE_GROUPS) | {"full"}


def test_dropping_every_column_gives_nan_not_a_crash(
    split: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series],
) -> None:
    """B2 has nothing but the calendar block, so its calendar row is empty by nature."""
    X_train, y_train, X_score, y_score = split
    whole = {"everything": tuple(X_train.columns)}

    result = ablate(X_train, y_train, X_score, y_score, groups=whole).set_index("group")

    assert result.loc[["everything"], "macro_f1_without"].isna().all()


def test_the_frozen_table_is_strict_json(
    split: tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series], tmp_path: Path
) -> None:
    """A dropped-everything row makes NaN, which is not JSON (RFC 8259)."""
    X_train, y_train, X_score, y_score = split
    table = ablate(
        X_train, y_train, X_score, y_score, groups={"everything": tuple(X_train.columns)}
    )
    path = write_ablation(table, tmp_path / "ablation.json")

    def _reject(constant: str) -> None:
        raise ValueError(f"non-standard JSON constant: {constant}")

    records = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject)
    assert records[0]["n_columns_dropped"] == 0
    assert records[1]["macro_f1_without"] is None
