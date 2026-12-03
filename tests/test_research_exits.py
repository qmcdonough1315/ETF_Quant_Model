"""Orthogonal confirmation + forecast-only exit rule unit tests."""

from __future__ import annotations

import pytest

from modules.research_card import research_assumptions
from modules.research_exits import (
    DEFAULT_CONFIRMATION_CUTOFF,
    blend_confirmation_score,
    decide_exit,
    drawdown_gate_score,
    evaluate_month_scores,
    exit_confirmation_assumptions,
    forecast_only_exit,
    forecast_weakness_score,
    periods_per_year_from_holds,
    resolve_exit_rule,
    should_exit_confirmation,
    summarize_exit_diagnostics,
    trailing_underperformance_score,
    wealth_drawdown,
)


def test_resolve_exit_rule_defaults_to_config_hero() -> None:
    assert resolve_exit_rule() == "signal_with_confirmation"
    assert resolve_exit_rule("calendar_3m") == "calendar_3m"
    assert resolve_exit_rule("signal_forecast_only") == "signal_forecast_only"


def test_forecast_alone_cannot_fire_hero_cutoff() -> None:
    # Max forecast contribution is 0.40 < 0.55 cutoff.
    blend = blend_confirmation_score(1.0, 0.0, 0.0)
    assert blend == pytest.approx(0.40)
    assert should_exit_confirmation(blend, cutoff=DEFAULT_CONFIRMATION_CUTOFF) is False


def test_orthogonal_legs_can_fire_without_forecast() -> None:
    blend = blend_confirmation_score(0.0, 1.0, 1.0)
    assert blend == pytest.approx(0.60)
    assert should_exit_confirmation(blend, cutoff=DEFAULT_CONFIRMATION_CUTOFF) is True


def test_forecast_plus_trail_crosses_cutoff() -> None:
    blend = blend_confirmation_score(1.0, 0.5, 0.0)
    assert blend == pytest.approx(0.575)
    assert should_exit_confirmation(blend) is True


def test_component_score_maps() -> None:
    assert forecast_weakness_score(-0.05) == pytest.approx(1.0)
    assert forecast_weakness_score(0.02) == pytest.approx(0.0)
    assert trailing_underperformance_score(-0.08) == pytest.approx(1.0)
    assert trailing_underperformance_score(0.0) == pytest.approx(0.0)
    assert drawdown_gate_score(0.0) == pytest.approx(0.0)
    assert drawdown_gate_score(-0.08) == pytest.approx(1.0)
    assert drawdown_gate_score(-0.04) == pytest.approx(0.5)


def test_forecast_only_default_n3() -> None:
    assert forecast_only_exit([-0.02, -0.02], n=3, threshold=-0.01) is False
    assert forecast_only_exit([-0.02, -0.02, -0.02], n=3, threshold=-0.01) is True
    assert forecast_only_exit([-0.02, -0.02, 0.0], n=3, threshold=-0.01) is False
    # N=2 sensitivity still available
    assert forecast_only_exit([-0.02, -0.02], n=2, threshold=-0.01) is True


def test_decide_exit_modes() -> None:
    scores = {"blend": 0.70}
    fire, reason = decide_exit(
        "signal_with_confirmation",
        scores=scores,
        recent_expected_3m=[-0.02, -0.02, -0.02],
        months_held=3,
        max_hold_months=12,
    )
    assert fire and reason == "confirmation"

    fire, reason = decide_exit(
        "signal_forecast_only",
        scores={"blend": 0.0},
        recent_expected_3m=[-0.02, -0.02, -0.02],
        months_held=3,
        max_hold_months=12,
    )
    assert fire and reason == "forecast_only"

    fire, reason = decide_exit(
        "signal_with_confirmation",
        scores={"blend": 0.1},
        recent_expected_3m=[-0.02] * 12,
        months_held=12,
        max_hold_months=12,
    )
    assert fire and reason == "max_hold"


def test_evaluate_month_scores_and_wealth_drawdown() -> None:
    wealth = [1.0, 1.02, 0.94]
    assert wealth_drawdown(wealth, lookback=3) == pytest.approx(0.94 / 1.02 - 1.0)
    scores = evaluate_month_scores(
        expected_3m=-0.04,
        strategy_monthly=[-0.02, -0.03, -0.04],
        voo_monthly=[0.01, 0.01, 0.01],
        wealth_path=wealth,
    )
    assert scores["forecast_weakness"] > 0.5
    assert scores["trailing_vs_voo"] > 0.5
    assert scores["blend"] > 0.4


def test_exit_diagnostics_correlation_and_holds() -> None:
    rows = [
        {
            "Holding_Months": 3,
            "Exit_Reason": "confirmation",
            "Hero_Exit_Flag": 1,
            "Forecast_Only_Exit_Flag": 0,
        },
        {
            "Holding_Months": 6,
            "Exit_Reason": "max_hold",
            "Hero_Exit_Flag": 0,
            "Forecast_Only_Exit_Flag": 1,
        },
        {
            "Holding_Months": 3,
            "Exit_Reason": "confirmation",
            "Hero_Exit_Flag": 1,
            "Forecast_Only_Exit_Flag": 1,
        },
    ]
    diag = summarize_exit_diagnostics(rows, hit_rate_vs_peer=0.5)
    assert diag["n_windows"] == 3
    assert diag["n_signal_exits"] == 2
    assert diag["holding_months"]["mean"] == pytest.approx(4.0)
    assert diag["n_hero_exits"] == 2
    assert diag["n_forecast_only_exits"] == 2
    assert diag["hit_rate_vs_peer"] == pytest.approx(0.5)
    assert diag["hero_vs_forecast_only_exit_corr"] is not None


def test_research_assumptions_expose_exit_confirmation() -> None:
    a = research_assumptions(exit_rule="signal_with_confirmation")
    assert a["exit_rule"] == "signal_with_confirmation"
    conf = a["exit_confirmation"]
    assert conf["weights"]["forecast_weakness"] == pytest.approx(0.40)
    assert conf["weights"]["trailing_vs_voo"] == pytest.approx(0.35)
    assert conf["weights"]["drawdown_gate"] == pytest.approx(0.25)
    assert conf["forecast_only_n"] == 3
    assert conf["confirmation_cutoff"] == pytest.approx(0.55)
    assert conf["cutoff_calibration"] == "covid_bear22_prior_not_hold_out"


def test_exit_confirmation_assumptions_forecast_only_profile() -> None:
    conf = exit_confirmation_assumptions(exit_rule="signal_forecast_only")
    assert conf["exit_rule"] == "signal_forecast_only"
    assert conf["forecast_only_n"] == 3
    assert 2 in conf["forecast_only_n_sensitivity"]


def test_periods_per_year_from_holds() -> None:
    assert periods_per_year_from_holds([3, 3, 3]) == pytest.approx(4.0)
    assert periods_per_year_from_holds([6, 6]) == pytest.approx(2.0)
