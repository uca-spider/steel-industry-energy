"""Train / validation / test splits and expanding-window CV folds.

The test period is locked (CLAUDE.md rule #1): it is only ever read through an
explicit unlock, so no ordinary code path can touch October-December.
"""

from enum import StrEnum

import pandas as pd


class Split(StrEnum):
    """The three fixed periods of the evaluation design."""

    TRAIN = "train"
    VAL = "val"
    TEST = "test"


SPLIT_RANGES: dict[Split, tuple[pd.Timestamp, pd.Timestamp]] = {
    Split.TRAIN: (pd.Timestamp("2018-01-01"), pd.Timestamp("2018-08-31")),
    Split.VAL: (pd.Timestamp("2018-09-01"), pd.Timestamp("2018-09-30")),
    Split.TEST: (pd.Timestamp("2018-10-01"), pd.Timestamp("2018-12-31")),
}


def select_split(df: pd.DataFrame, split: Split, *, unlock_test: bool = False) -> pd.DataFrame:
    """Return the rows whose ``operational_day`` falls in ``split``.

    Reading :attr:`Split.TEST` requires ``unlock_test=True``; without it this
    raises, which is what keeps the locked test period out of model selection.
    """
    if split is Split.TEST and not unlock_test:
        raise PermissionError(
            "the test split is locked; pass unlock_test=True (only `steel evaluate --final` may)"
        )
    start, end = SPLIT_RANGES[split]
    day = df["operational_day"]
    return df[(day >= start) & (day <= end)]


def operational_days(df: pd.DataFrame) -> pd.DatetimeIndex:
    """Sorted unique operational days present in ``df``."""
    return pd.DatetimeIndex(sorted(df["operational_day"].unique()))


def expanding_cv_folds(
    days: pd.DatetimeIndex,
    n_folds: int = 4,
    fold_days: int = 14,
) -> list[tuple[pd.DatetimeIndex, pd.DatetimeIndex]]:
    """Expanding-window folds: the last ``n_folds * fold_days`` days are the blocks.

    Fold *i* validates on its own consecutive block and trains on every day
    before it, so the training window grows while the blocks never overlap.
    """
    needed = n_folds * fold_days
    if len(days) < needed + 1:
        raise ValueError(f"need more than {needed} days for {n_folds} folds, got {len(days)}")

    first_block_start = len(days) - needed
    folds: list[tuple[pd.DatetimeIndex, pd.DatetimeIndex]] = []
    for i in range(n_folds):
        start = first_block_start + i * fold_days
        stop = start + fold_days
        folds.append((days[:start], days[start:stop]))
    return folds
