from pathlib import Path

import pandas as pd
import pytest

from steel_energy.config import load_data_config
from steel_energy.evaluation.splits import Split, select_split
from steel_energy.models.schedule import (
    apply_schedule_table,
    build_schedule_table,
    day_type,
    is_winter,
    load_schedule_table,
    write_schedule_table,
)


def test_is_winter_covers_nov_to_feb() -> None:
    days = pd.Series(
        pd.to_datetime(
            ["2018-11-15", "2018-12-10", "2018-01-20", "2018-02-05", "2018-03-01", "2018-10-31"]
        )
    )
    assert list(is_winter(days)) == [True, True, True, True, False, False]


def test_day_type_maps_holiday_to_sunday() -> None:
    wednesday = pd.Series(pd.to_datetime(["2018-03-07"]))
    assert list(day_type(wednesday)) == ["Weekday"]
    assert list(day_type(wednesday, holidays={pd.Timestamp("2018-03-07")})) == ["Sunday"]


def test_day_type_distinguishes_saturday_and_sunday() -> None:
    weekend = pd.Series(pd.to_datetime(["2018-03-03", "2018-03-04"]))
    assert list(day_type(weekend)) == ["Saturday", "Sunday"]


def _train_frame() -> pd.DataFrame:
    # Three Wednesdays in March (non-winter, Weekday), same slot 40.
    return pd.DataFrame(
        {
            "operational_day": pd.to_datetime(["2018-03-07", "2018-03-14", "2018-03-21"]),
            "slot": [40, 40, 40],
            "Load_Type": ["Medium_Load", "Medium_Load", "Light_Load"],
        }
    )


def test_build_schedule_table_takes_the_mode() -> None:
    table = build_schedule_table(_train_frame())
    assert len(table) == 1
    row = table.iloc[0]
    assert bool(row["winter"]) is False
    assert row["day_type"] == "Weekday"
    assert int(row["slot"]) == 40
    assert row["Load_Type"] == "Medium_Load"


def test_apply_schedule_table_reproduces_known_key() -> None:
    table = build_schedule_table(_train_frame())
    target = pd.DataFrame({"operational_day": pd.to_datetime(["2018-04-04"]), "slot": [40]})
    assert list(apply_schedule_table(target, table)) == ["Medium_Load"]


def test_apply_schedule_table_uses_fallback_for_unseen_key() -> None:
    table = build_schedule_table(_train_frame())
    target = pd.DataFrame({"operational_day": pd.to_datetime(["2018-04-04"]), "slot": [41]})
    predicted = apply_schedule_table(target, table)
    assert list(predicted) == ["Light_Load"]
    assert predicted.notna().all()


def test_round_trip(tmp_path: Path) -> None:
    table = build_schedule_table(_train_frame())
    path = write_schedule_table(table, tmp_path / "tariff_periods.csv")
    back = load_schedule_table(path)
    pd.testing.assert_frame_equal(back, table)


def test_load_schedule_table_reads_booleans(tmp_path: Path) -> None:
    path = tmp_path / "table.csv"
    path.write_text(
        "winter,day_type,slot,Load_Type\nTrue,Weekday,0,Light_Load\nFalse,Weekday,1,Medium_Load\n",
        encoding="utf-8",
    )

    table = load_schedule_table(path)

    assert table["winter"].tolist() == [True, False]


def test_load_schedule_table_rejects_an_unparseable_winter_value(tmp_path: Path) -> None:
    """`astype(bool)` would silently turn "maybe" into True."""
    path = tmp_path / "bad.csv"
    path.write_text(
        "winter,day_type,slot,Load_Type\nmaybe,Weekday,0,Light_Load\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="winter"):
        load_schedule_table(path)


def test_load_schedule_table_rejects_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / "dupes.csv"
    path.write_text(
        "winter,day_type,slot,Load_Type\nFalse,Weekday,0,Light_Load\nFalse,Weekday,0,Medium_Load\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate"):
        load_schedule_table(path)


def test_committed_schedule_table_matches_a_train_only_rebuild() -> None:
    """The committed CSV must be reproducible from the train split alone."""
    cfg = load_data_config()
    processed = cfg.processed_dir / "steel.parquet"
    if not processed.is_file() or not Path(cfg.schedule_path).is_file():
        pytest.skip("processed parquet or schedule table absent")

    train = select_split(pd.read_parquet(processed), Split.TRAIN)
    rebuilt = build_schedule_table(train)
    committed = load_schedule_table(cfg.schedule_path)

    pd.testing.assert_frame_equal(
        rebuilt.reset_index(drop=True), committed.reset_index(drop=True), check_dtype=False
    )
