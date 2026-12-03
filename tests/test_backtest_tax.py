"""Federal-only research TLH helpers (no network / Alpaca)."""

from __future__ import annotations

import pytest

from modules.backtest_tax import (
    DEFAULT_FEDERAL_LT,
    DEFAULT_FEDERAL_ST,
    DISCLAIMER,
    EXIT_GAIN_OFFSET,
    EXIT_LTCG_NO_ALLOC,
    EXIT_TLH_NO_ALLOC,
    EXIT_TLH_ROTATE,
    active_wash_restricted_tickers,
    after_tax_block,
    build_tax_rates,
    decide_lot_exit,
    estimated_tax_benefit_on_loss,
    holding_period_days,
    identical_set,
    is_wash_restricted,
    resolve_tax_model,
    resolve_tax_scenario,
    sort_lots_least_gain_first,
    tax_assumptions_for_pack,
)
from modules.research_card import research_assumptions


def test_federal_only_rates_are_hero_default() -> None:
    rates = build_tax_rates()
    assert rates.scenario == "federal_only"
    assert rates.long_term == pytest.approx(DEFAULT_FEDERAL_LT)
    assert rates.short_term == pytest.approx(DEFAULT_FEDERAL_ST)
    assert rates.state_rate is None
    assert "not legal" in rates.disclaimer.lower()


def test_federal_plus_state_adds_optional_state() -> None:
    rates = build_tax_rates(scenario="federal_plus_state", state_rate=0.0575)
    assert rates.scenario == "federal_plus_state"
    assert rates.long_term == pytest.approx(DEFAULT_FEDERAL_LT + 0.0575)
    assert rates.short_term == pytest.approx(DEFAULT_FEDERAL_ST + 0.0575)
    assert rates.state_rate == pytest.approx(0.0575)


def test_resolve_tax_model_with_tlh_forces_on() -> None:
    assert resolve_tax_model("off", with_tlh=True) == "on"
    assert resolve_tax_model() == "off"
    assert resolve_tax_scenario() == "federal_only"


def test_decide_lot_exit_tlh_paths() -> None:
    # Below min hold → hold
    assert (
        decide_lot_exit(
            hold_days=30,
            unrealized_pnl_usd=-100.0,
            still_allocated=False,
            cum_realized_gains=0.0,
            cum_realized_losses=0.0,
        )
        is None
    )
    # Loss, dropped → harvest
    assert (
        decide_lot_exit(
            hold_days=100,
            unrealized_pnl_usd=-50.0,
            still_allocated=False,
            cum_realized_gains=0.0,
            cum_realized_losses=0.0,
        )
        == EXIT_TLH_NO_ALLOC
    )
    # Loss, still allocated → rotate
    assert (
        decide_lot_exit(
            hold_days=100,
            unrealized_pnl_usd=-50.0,
            still_allocated=True,
            cum_realized_gains=0.0,
            cum_realized_losses=0.0,
        )
        == EXIT_TLH_ROTATE
    )
    # ST gain, no allocation, enough harvested losses → offset
    assert (
        decide_lot_exit(
            hold_days=120,
            unrealized_pnl_usd=40.0,
            still_allocated=False,
            cum_realized_gains=0.0,
            cum_realized_losses=100.0,
        )
        == EXIT_GAIN_OFFSET
    )
    # LT gain, no allocation → LTCG exit
    assert (
        decide_lot_exit(
            hold_days=400,
            unrealized_pnl_usd=40.0,
            still_allocated=False,
            cum_realized_gains=0.0,
            cum_realized_losses=0.0,
        )
        == EXIT_LTCG_NO_ALLOC
    )
    # ST gain without enough offset → hold
    assert (
        decide_lot_exit(
            hold_days=120,
            unrealized_pnl_usd=40.0,
            still_allocated=False,
            cum_realized_gains=0.0,
            cum_realized_losses=10.0,
        )
        is None
    )


def test_wash_sale_and_identical_peers() -> None:
    assert "VOO" in identical_set("SPY")
    wash = {"SPY": "2024-01-01"}
    assert is_wash_restricted(wash, "VOO", "2024-01-15")
    assert not is_wash_restricted(wash, "VOO", "2024-02-15")
    banned = active_wash_restricted_tickers(wash, "2024-01-10")
    assert "SPY" in banned and "IVV" in banned


def test_hifo_sort_and_tax_benefit() -> None:
    lots = [
        {
            "id": "low",
            "ticker": "QQQ",
            "shares": 10.0,
            "cost_per_share": 100.0,
            "opened_on": "2024-01-01",
        },
        {
            "id": "high",
            "ticker": "QQQ",
            "shares": 10.0,
            "cost_per_share": 200.0,
            "opened_on": "2024-02-01",
        },
    ]
    ordered = sort_lots_least_gain_first(lots, {"QQQ": 150.0})
    # High basis (loss) before low basis (gain)
    assert ordered[0]["id"] == "high"
    assert ordered[1]["id"] == "low"

    rates = build_tax_rates()
    # ST loss → 40.8% benefit
    assert estimated_tax_benefit_on_loss(-100.0, 100, rates) == pytest.approx(40.8)
    # LT loss → 23.8% benefit
    assert estimated_tax_benefit_on_loss(-100.0, 400, rates) == pytest.approx(23.8)
    assert estimated_tax_benefit_on_loss(50.0, 100, rates) == 0.0
    assert holding_period_days("2024-01-01", "2024-04-01") == 91


def test_after_tax_block_pre_tax_default() -> None:
    block = after_tax_block()
    assert block["status"] == "pre_tax_default"
    assert block["tax_model"] == "off"
    assert block["tax_scenario"] == "federal_only"
    assert block["after_tax_return"] is None
    assert block["scope"] == "etf_leg_only"
    assert "not legal" in block["disclaimer"].lower()

    enabled = after_tax_block(with_tlh=True)
    assert enabled["tax_model"] == "on"
    assert enabled["status"] == "enabled_pending_sim"


def test_research_assumptions_expose_federal_tax_rates() -> None:
    a = research_assumptions()
    assert a["tax_model"] == "off"
    assert a["with_tlh"] is False
    assert a["tax_scenario"] == "federal_only"
    assert a["tax_rates"]["long_term"] == pytest.approx(0.238)
    assert a["tax_rates"]["short_term"] == pytest.approx(0.408)
    assert a["tax_rates"]["state_rate"] is None
    assert a["tax_rates"]["scope"] == "etf_leg_only"
    assert DISCLAIMER.split("—")[0].strip() in a["note"] or "not legal" in a["note"].lower()

    on = research_assumptions(with_tlh=True, tax_scenario="federal_plus_state")
    assert on["tax_model"] == "on"
    assert on["with_tlh"] is True
    assert on["tax_scenario"] == "federal_plus_state"
    assert on["tax_rates"]["state_rate"] == pytest.approx(0.0575)

    flat = tax_assumptions_for_pack(with_tlh=False)
    assert flat["tax_model"] == "off"
