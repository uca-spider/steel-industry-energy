"""Whole-day summaries of D-1 and D-7, plus D-1 electrical means."""

import pandas as pd

from steel_energy.features.aggregates import (
    AGGREGATE_COLUMNS,
    AGGREGATE_SLOTS,
    PRODUCTION_DAY_KWH,
    PRODUCTION_INTERVAL_KWH,
    aggregate_features,
    day_summary,
)

SLOTS = 96
START = pd.Timestamp("2018-03-01")


def _day_rows(
    day: pd.Timestamp,
    usage: list[float],
    *,
    slots: range | None = None,
    pf_lagging: float = 70.0,
    pf_leading: float = 100.0,
    kvarh_lagging: float = 2.0,
    kvarh_leading: float = 0.5,
) -> list[dict[str, object]]:
    span = slots if slots is not None else range(SLOTS)
    return [
        {
            "timestamp": day + pd.Timedelta(minutes=15 * (slot + 1)),
            "operational_day": day,
            "slot": slot,
            "Usage_kWh": usage[slot],
            "Lagging_Current_Reactive.Power_kVarh": kvarh_lagging,
            "Leading_Current_Reactive_Power_kVarh": kvarh_leading,
            "Lagging_Current_Power_Factor": pf_lagging,
            "Leading_Current_Power_Factor": pf_leading,
        }
        for slot in span
    ]


def _producing_profile(start_slot: int = 24, level: float = 60.0) -> list[float]:
    return [level if slot >= start_slot else 3.0 for slot in range(SLOTS)]


def test_day_summary_totals_peak_and_start_slot() -> None:
    usage = _producing_profile(start_slot=24, level=60.0)
    usage[50] = 180.0  # a clear peak
    history = pd.DataFrame(_day_rows(START, usage))

    summary = day_summary(history, START)

    assert summary["start_slot"] == 24
    assert summary["peak"] == 180.0
    assert summary["total"] == sum(usage[slot] for slot in AGGREGATE_SLOTS)
    assert summary["is_production"] == 1.0


def test_idle_day_is_not_a_production_day() -> None:
    history = pd.DataFrame(_day_rows(START, [3.0] * SLOTS))

    summary = day_summary(history, START)

    assert summary["total"] == 3.0 * len(AGGREGATE_SLOTS)
    assert summary["total"] < PRODUCTION_DAY_KWH
    assert summary["is_production"] == 0.0
    assert pd.isna(summary["start_slot"])


def test_both_lag_days_use_the_same_slot_window() -> None:
    """D-7 has slot 95 and D-1 never does; the totals must still match."""
    usage = _producing_profile()
    target = START + pd.Timedelta(days=8)
    d1 = target - pd.Timedelta(days=1)
    d7 = target - pd.Timedelta(days=7)
    history = pd.DataFrame(
        _day_rows(d7, usage)  # all 96 slots
        + _day_rows(d1, usage, slots=range(95))  # slot 95 has not closed
    )

    result = aggregate_features(history, target)

    assert result["d1_total"].equals(result["d7_total"])
    assert result["d1_peak"].equals(result["d7_peak"])


def test_missing_source_day_gives_nan_columns() -> None:
    target = START + pd.Timedelta(days=8)
    history = pd.DataFrame(_day_rows(target - pd.Timedelta(days=1), _producing_profile()))

    result = aggregate_features(history, target)

    assert len(result) == SLOTS
    assert list(result.columns) == list(AGGREGATE_COLUMNS)
    assert result["d7_total"].isna().all()
    assert result["d1_total"].notna().all()


def test_electrical_means_cover_only_d_minus_1() -> None:
    target = START + pd.Timedelta(days=8)
    history = pd.DataFrame(
        _day_rows(
            target - pd.Timedelta(days=1),
            _producing_profile(),
            pf_lagging=81.5,
            kvarh_lagging=7.25,
        )
        + _day_rows(
            target - pd.Timedelta(days=7),
            _producing_profile(),
            pf_lagging=10.0,
            kvarh_lagging=99.0,
        )
    )

    result = aggregate_features(history, target)

    assert (result["d1_mean_lagging_pf"] == 81.5).all()
    assert (result["d1_mean_lagging_kvarh"] == 7.25).all()
    assert "d7_mean_lagging_pf" not in result.columns


def test_aggregate_values_repeat_across_the_day() -> None:
    target = START + pd.Timedelta(days=8)
    history = pd.DataFrame(_day_rows(target - pd.Timedelta(days=1), _producing_profile()))

    result = aggregate_features(history, target)

    assert result["d1_total"].nunique() == 1


def test_thresholds_come_from_the_training_split() -> None:
    assert PRODUCTION_DAY_KWH == 600.0
    assert PRODUCTION_INTERVAL_KWH == 10.0
    assert range(0, 95) == AGGREGATE_SLOTS
