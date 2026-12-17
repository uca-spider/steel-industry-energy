"""Error analysis slices the scored frame so each miss can be explained.

design.md makes this mandatory: a headline MAE hides whether the model fails on
a few shutdown days or steadily across every shift.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from steel_energy.evaluation.backtest import SLOTS_PER_DAY
from steel_energy.evaluation.error_analysis import (
    DEVIATING_DAY_COLUMNS,
    classify_confusions,
    deviating_day_table,
    error_by_day_class,
    error_by_hour,
    error_by_weekday,
    worst_days,
)
from steel_energy.models.baselines_classify import deviating_day_mask

START = pd.Timestamp("2018-01-01")  # a Monday


def _scored(day_errors: dict[int, float], *, n_days: int = 15) -> pd.DataFrame:
    """One row per (day, slot); day ``i`` is wrong by ``day_errors[i]`` per slot."""
    rows = []
    for offset in range(n_days):
        error = day_errors.get(offset, 0.0)
        for slot in range(SLOTS_PER_DAY):
            rows.append(
                {
                    "operational_day": START + pd.Timedelta(days=offset),
                    "slot": slot,
                    "y_true": 50.0,
                    "y_pred": 50.0 + error,
                }
            )
    return pd.DataFrame(rows)


def test_error_by_hour_has_24_rows_and_averages_four_slots() -> None:
    scored = _scored({}, n_days=1)
    # Slots 0-3 are hour 0: errors 1, 2, 3, 4 -> MAE 2.5.
    for slot, error in enumerate([1.0, 2.0, 3.0, 4.0]):
        scored.loc[scored["slot"] == slot, "y_pred"] = 50.0 + error

    result = error_by_hour(scored)

    assert len(result) == 24
    assert list(result["hour"]) == list(range(24))
    assert result.set_index("hour").loc[0, "mae"] == pytest.approx(2.5)
    assert result.set_index("hour").loc[0, "n"] == 4


def test_error_by_weekday_names_every_day_present() -> None:
    result = error_by_weekday(_scored({0: 10.0}))

    by_weekday = result.set_index("day_of_week")["mae"]
    assert (by_weekday.loc[["Monday"]] > 0.0).all()
    assert set(result["day_of_week"]) <= {
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    }


def test_error_by_day_class_separates_holidays_from_working_days() -> None:
    holiday = START + pd.Timedelta(days=2)
    scored = _scored({2: 8.0})

    result = error_by_day_class(scored, holidays={holiday})

    by_class = result.set_index("day_class")
    assert by_class.loc["holiday", "mae"] == pytest.approx(8.0)
    assert by_class.loc["working_day", "mae"] == pytest.approx(0.0)


def test_worst_days_are_ordered_and_limited() -> None:
    day_errors = {offset: float(offset + 1) for offset in range(15)}

    result = worst_days(_scored(day_errors), n=10, holidays=set())

    assert len(result) == 10
    assert result.iloc[0]["operational_day"] == START + pd.Timedelta(days=14)
    assert list(result["daily_total_error"]) == sorted(result["daily_total_error"], reverse=True)


def test_worst_days_explain_each_day() -> None:
    result = worst_days(_scored(dict.fromkeys(range(15), 1.0)), n=10, holidays=set())

    for column in ("is_holiday", "day_type", "was_production_day", "mae"):
        assert result[column].notna().all(), column


def test_the_report_bundles_every_mandatory_breakdown(tmp_path: Path) -> None:
    """design.md makes these four breakdowns mandatory for every forecast model.

    Before this existed the module had no caller outside its own tests, so the
    analysis could not be refreshed when the model changed -- and it silently
    went stale once already.
    """
    from steel_energy.evaluation.error_analysis import write_error_analysis

    path = write_error_analysis(_scored({3: 5.0}), tmp_path / "ea.json", holidays=set())

    report = json.loads(path.read_text(encoding="utf-8"))
    assert set(report) == {"by_hour", "by_weekday", "by_day_class", "worst_days"}
    assert len(report["by_hour"]) == 24
    assert report["worst_days"][0]["operational_day"] == "2018-01-04"


# --- Task B: deviating-day analysis -------------------------------------------------
#
# The classification gate is scored on deviating days only, so each of those days
# has to be explainable one at a time rather than counted in aggregate.

NEW_YEAR = pd.Timestamp("2018-01-01")


def _labelled(n_days: int = 6) -> pd.DataFrame:
    """One row per (day, slot), every row truly ``Medium_Load``."""
    rows = [
        {
            "operational_day": START + pd.Timedelta(days=offset),
            "slot": slot,
            "Load_Type": "Medium_Load",
        }
        for offset in range(n_days)
        for slot in range(SLOTS_PER_DAY)
    ]
    return pd.DataFrame(rows)


def _predictions(df: pd.DataFrame, wrong: dict[int, int]) -> pd.Series:
    """Predict ``Medium_Load`` everywhere, except ``wrong[day offset]`` slots."""
    y_pred = pd.Series("Medium_Load", index=df.index, dtype="object")
    for offset, count in wrong.items():
        day = START + pd.Timedelta(days=offset)
        hit = (df["operational_day"] == day) & (df["slot"] < count)
        y_pred[hit] = "Light_Load"
    return y_pred


def test_confusions_count_every_masked_mistake() -> None:
    df = _labelled()
    y_pred = _predictions(df, {2: 10})
    mask = deviating_day_mask(df, y_pred)

    confusions = classify_confusions(
        df["Load_Type"], y_pred, operational_day=df["operational_day"], mask=mask
    )

    # Only day 2 is masked (96 rows); 10 of them were called Light_Load.
    pairs = {(row.y_true, row.y_pred): row.n for row in confusions.itertuples()}
    assert pairs == {("Medium_Load", "Medium_Load"): 86, ("Medium_Load", "Light_Load"): 10}


def test_every_deviating_day_gets_a_row_with_a_reason() -> None:
    df = _labelled()
    y_pred = _predictions(df, {0: 4, 2: 10})
    mask = deviating_day_mask(df, y_pred)

    table = deviating_day_table(df, y_pred, mask=mask, holidays={NEW_YEAR})

    assert len(table) == 2
    for column in ("day_type", "is_holiday", "dominant_true", "dominant_pred"):
        assert table[column].notna().all()
    first = table.set_index("operational_day").loc[NEW_YEAR]
    assert bool(first["is_holiday"]) is True
    assert first["n_wrong"] == 4
    assert first["accuracy"] == pytest.approx(92 / 96)


def test_an_empty_mask_gives_an_empty_table_not_a_crash() -> None:
    df = _labelled()
    y_pred = _predictions(df, {})
    mask = deviating_day_mask(df, y_pred)

    table = deviating_day_table(df, y_pred, mask=mask)

    assert table.empty
    assert list(table.columns) == list(DEVIATING_DAY_COLUMNS)
