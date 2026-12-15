"""Charts are built from the frozen reports, so they cannot drift from them."""

import json
from pathlib import Path

import pytest

from steel_energy.evaluation.charts import DARK, LIGHT, build_figure, write_charts

LADDER = {
    "_meta": {"best_stage": "stage3_lgbm_quantile", "best_mae": "8.817111", "gate_met": "no"},
    "stage1_ridge": {"mae": 11.45, "mae_ci_low": 10.15, "mae_ci_high": 12.81},
    "stage2_lgbm_l1": {"mae": 8.99, "mae_ci_low": 6.83, "mae_ci_high": 11.19},
    "stage3_lgbm_quantile": {"mae": 8.82, "mae_ci_low": 6.71, "mae_ci_high": 10.94},
    "stage4_two_stage": {"mae": 9.77, "mae_ci_low": 7.61, "mae_ci_high": 12.05},
}
BASELINES = {
    "forecast_yesterday": {"mae": 12.60, "mae_ci_low": 9.82, "mae_ci_high": 15.41},
    "forecast_last_week": {"mae": 11.69, "mae_ci_low": 9.30, "mae_ci_high": 14.09},
    "forecast_average_profile_4w": {"mae": 9.70, "mae_ci_low": 7.58, "mae_ci_high": 12.01},
}
ANALYSIS = {
    "by_hour": [{"hour": h, "mae": 10.0 + h, "bias": 0.0, "n": 120} for h in range(24)],
    "by_weekday": [{"day_of_week": "Monday", "mae": 15.1, "bias": 0.0, "n": 384}],
    "by_day_class": [{"day_class": "holiday", "mae": 10.5, "bias": 10.4, "n": 384}],
    "worst_days": [
        {
            "operational_day": "2018-09-27",
            "daily_total_error": 2257.0,
            "mae": 23.77,
            "actual_total": 2810.0,
            "predicted_total": 553.0,
            "is_holiday": False,
            "day_type": "Weekday",
            "was_production_day": True,
        }
    ],
}


def test_the_figure_has_all_four_mandatory_panels() -> None:
    figure = build_figure(LADDER, BASELINES, ANALYSIS)

    assert len(figure.axes) == 4


@pytest.mark.parametrize("theme", [LIGHT, DARK], ids=["light", "dark"])
def test_both_themes_render_without_a_display(theme: object) -> None:
    """The Agg backend means CI can render these with no window system."""
    figure = build_figure(LADDER, BASELINES, ANALYSIS, theme=theme)  # type: ignore[arg-type]

    assert figure.get_figwidth() > 0


def test_write_charts_emits_a_light_and_a_dark_png(tmp_path: Path) -> None:
    for name, payload in (
        ("forecast_validation.json", LADDER),
        ("baselines_validation.json", BASELINES),
        ("forecast_error_analysis.json", ANALYSIS),
    ):
        (tmp_path / name).write_text(json.dumps(payload), encoding="utf-8")

    written = write_charts(tmp_path)

    assert [path.name for path in written] == [
        "forecast_validation_light.png",
        "forecast_validation_dark.png",
    ]
    assert all(path.stat().st_size > 1000 for path in written)
