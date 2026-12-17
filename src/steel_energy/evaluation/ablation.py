"""Feature-group ablation for Task B.

design.md: "Ablasi kelompok fitur dilaporkan supaya kontribusi masing-masing
terlihat." Each row refits the model without one group and reports how much
macro-F1 moved, so a reader can see which group is carrying the result rather
than inferring it from a feature-importance chart.

The groups are deliberately **overlapping views, not a partition**: `tariff`
and `holiday` are single columns that also belong to the `calendar` block.
Dropping `calendar` therefore removes `tariff_period` and `is_holiday` too.
The deltas are marginal contributions of each view and do not sum to anything.
"""

import json
import math
from pathlib import Path

import pandas as pd

from steel_energy.evaluation.metrics import macro_f1
from steel_energy.features.classify import (
    CLASSIFY_CALENDAR_COLUMNS,
    CLASSIFY_ELECTRICAL_COLUMNS,
)
from steel_energy.models.classify_lgbm import fit_lgbm_classifier

FULL = "full"

FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "calendar": CLASSIFY_CALENDAR_COLUMNS,
    "tariff": ("tariff_period",),
    "holiday": ("is_holiday",),
    "electrical": CLASSIFY_ELECTRICAL_COLUMNS,
}


def _score(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_score: pd.DataFrame,
    y_score: pd.Series,
    *,
    drop: tuple[str, ...],
    seed: int,
) -> float:
    keep = [column for column in X_train.columns if column not in drop]
    if not keep:
        return float("nan")
    model = fit_lgbm_classifier(X_train[keep], y_train, seed=seed)
    return macro_f1(y_score, model.predict(X_score[keep]))


def ablate(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_score: pd.DataFrame,
    y_score: pd.Series,
    *,
    groups: dict[str, tuple[str, ...]] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """One row per group plus a ``full`` row.

    ``delta_vs_full`` is negative when dropping the group hurt, which is the
    direction a reader expects from "this group contributes".
    """
    chosen = FEATURE_GROUPS if groups is None else groups
    full_score = _score(X_train, y_train, X_score, y_score, drop=(), seed=seed)

    rows = [
        {
            "group": FULL,
            "macro_f1_without": full_score,
            "delta_vs_full": 0.0,
            "n_columns_dropped": 0,
        }
    ]
    for name, columns in chosen.items():
        present = tuple(c for c in columns if c in X_train.columns)
        score = _score(X_train, y_train, X_score, y_score, drop=present, seed=seed)
        rows.append(
            {
                "group": name,
                "macro_f1_without": score,
                "delta_vs_full": score - full_score,
                "n_columns_dropped": len(present),
            }
        )
    return pd.DataFrame(rows)


def write_ablation(table: pd.DataFrame, path: Path) -> Path:
    """Freeze the table as JSON records, beside the other frozen reports.

    Undefined scores (NaN -- a group whose removal leaves no columns) are
    written as ``null``, matching
    :func:`steel_energy.evaluation.baseline_report.write_baseline_report`.
    ``NaN`` is not in RFC 8259: Python reads it back, but ``JSON.parse``, ``jq``
    and Go reject the whole file, and this report is linked from the README.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    records = [
        {
            key: (None if isinstance(value, float) and not math.isfinite(value) else value)
            for key, value in record.items()
        }
        for record in table.to_dict(orient="records")
    ]
    destination.write_text(
        json.dumps(records, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    return destination
