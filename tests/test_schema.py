import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from steel_energy.data.schema import check_dataset_level, validate_frame


def test_valid_frame_passes(valid_frame: pd.DataFrame) -> None:
    out = validate_frame(valid_frame)
    assert len(out) == 3
    check_dataset_level(valid_frame, None)


def test_negative_usage_rejected(valid_frame: pd.DataFrame) -> None:
    bad = valid_frame.copy()
    bad.loc[0, "Usage_kWh"] = -1.0
    with pytest.raises(SchemaErrors):
        validate_frame(bad)


def test_power_factor_out_of_range_rejected(valid_frame: pd.DataFrame) -> None:
    bad = valid_frame.copy()
    bad.loc[0, "Leading_Current_Power_Factor"] = 150.0
    with pytest.raises(SchemaErrors):
        validate_frame(bad)


def test_unknown_load_type_rejected(valid_frame: pd.DataFrame) -> None:
    bad = valid_frame.copy()
    bad.loc[0, "Load_Type"] = "Foo"
    with pytest.raises(SchemaErrors):
        validate_frame(bad)


def test_nsm_inconsistent_rejected(valid_frame: pd.DataFrame) -> None:
    bad = valid_frame.copy()
    bad.loc[0, "NSM"] = 12345
    with pytest.raises(SchemaErrors):
        validate_frame(bad)


def test_gap_in_timestamps_rejected(valid_frame: pd.DataFrame) -> None:
    gapped = valid_frame.drop(index=1).reset_index(drop=True)
    with pytest.raises(ValueError):
        check_dataset_level(gapped, None)
