import pandas as pd
import pytest

from steel_energy.evaluation.splits import (
    Split,
    expanding_cv_folds,
    operational_days,
    select_split,
)


@pytest.fixture
def year_frame() -> pd.DataFrame:
    """One row per operational day of 2018."""
    days = pd.date_range("2018-01-01", "2018-12-31", freq="D")
    return pd.DataFrame({"operational_day": days, "value": range(len(days))})


def test_split_ranges_cover_expected_day_counts(year_frame: pd.DataFrame) -> None:
    assert len(operational_days(select_split(year_frame, Split.TRAIN))) == 243
    assert len(operational_days(select_split(year_frame, Split.VAL))) == 30
    assert len(operational_days(select_split(year_frame, Split.TEST, unlock_test=True))) == 92


def test_select_split_train_excludes_september(year_frame: pd.DataFrame) -> None:
    train = select_split(year_frame, Split.TRAIN)
    assert not (train["operational_day"].dt.month == 9).any()
    assert train["operational_day"].max() == pd.Timestamp("2018-08-31")


def test_select_test_split_refused_by_default(year_frame: pd.DataFrame) -> None:
    with pytest.raises(PermissionError):
        select_split(year_frame, Split.TEST)


def test_expanding_cv_folds_are_consecutive_and_expanding(year_frame: pd.DataFrame) -> None:
    train_days = operational_days(select_split(year_frame, Split.TRAIN))
    folds = expanding_cv_folds(train_days, n_folds=4, fold_days=14)

    assert len(folds) == 4
    previous_train_len = 0
    previous_val_end: pd.Timestamp | None = None
    for fold_train, fold_val in folds:
        assert len(fold_val) == 14
        assert fold_train[-1] == fold_val[0] - pd.Timedelta(days=1)
        assert len(fold_train) > previous_train_len
        if previous_val_end is not None:
            assert fold_val[0] == previous_val_end + pd.Timedelta(days=1)
        previous_train_len = len(fold_train)
        previous_val_end = fold_val[-1]

    assert folds[-1][1][-1] == train_days[-1]
