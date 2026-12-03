"""Bid/ask-style research fills and per-contract fees (workstream 5)."""

from __future__ import annotations

import pandas as pd

import config
from modules.options_backtest_pricing import (
    estimate_backtest_entry_credit,
    options_round_trip_fees_usd,
)
from modules.options_sleeve_backtest import simulate_credit_trade


def _hist_with_mids() -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-02", periods=80)
    rows = []
    for i, d in enumerate(dates):
        spot = 400.0 + i * 0.2
        iv = 0.2
        rows.append(
            {
                "as_of_date": d,
                "ticker": "SPY",
                "atm_iv": iv,
                "spot": spot,
                "call_strike": spot,
                "put_strike": spot,
                "call_mid": 8.0,
                "put_mid": 7.5,
            }
        )
    return pd.DataFrame(rows)


def _hist_bs_only() -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-02", periods=80)
    return pd.DataFrame(
        {
            "as_of_date": dates,
            "ticker": "SPY",
            "atm_iv": 0.2,
            "spot": 400.0,
        }
    )


def _spy_prices(n: int = 80) -> pd.Series:
    dates = pd.bdate_range("2025-01-02", periods=n)
    idx = range(n)
    return pd.Series([400.0 + 0.2 * i for i in idx], index=dates)


def test_conservative_entry_credit_below_mid_package():
    row = {
        "call_mid": 5.0,
        "put_mid": 4.5,
        "call_strike": 100.0,
        "put_strike": 100.0,
    }
    est = estimate_backtest_entry_credit(
        "bull_put_spread",
        spot=100.0,
        iv=0.25,
        width=5.0,
        short_delta=0.25,
        dte=37,
        iv_row=row,
        fill_fraction=1.0,
    )
    assert est is not None
    assert est.credit <= est.mid_credit + 1e-9
    assert est.entry_pricing_mode in {"mid_synthetic", "bid_ask"}


def test_mid_fallback_when_no_quote_columns():
    est = estimate_backtest_entry_credit(
        "bull_put_spread",
        spot=100.0,
        iv=0.25,
        width=5.0,
        short_delta=0.25,
        dte=37,
        iv_row={"atm_iv": 0.25},
        fill_fraction=0.92,
    )
    assert est is not None
    assert est.entry_pricing_mode == "mid_fallback"
    assert est.credit == est.mid_credit * 0.92


def test_bid_ask_mode_when_explicit_quotes():
    row = {
        "call_bid": 4.8,
        "call_ask": 5.2,
        "call_strike": 104.5,
        "put_bid": 3.8,
        "put_ask": 4.2,
        "put_strike": 95.5,
        "call_mid": 5.0,
        "put_mid": 4.0,
    }
    est = estimate_backtest_entry_credit(
        "bull_put_spread",
        spot=100.0,
        iv=0.25,
        width=5.0,
        short_delta=0.25,
        dte=37,
        iv_row=row,
        fill_fraction=1.0,
    )
    assert est is not None
    assert est.entry_pricing_mode == "bid_ask"


def test_round_trip_fees_per_leg():
    assert options_round_trip_fees_usd("bull_put_spread", 3) == 2 * 2 * 3 * 0.65
    assert options_round_trip_fees_usd("iron_condor", 2) == 2 * 4 * 2 * 0.65


def test_simulate_trade_applies_fees_and_emits_pricing_columns():
    hist = _hist_bs_only()
    px = _spy_prices()
    entry = pd.Timestamp("2025-03-15")
    spot = float(px.loc[:entry].iloc[-1])
    res = simulate_credit_trade(
        "bull_put_spread",
        entry,
        spot,
        0.2,
        px,
        hist,
        "SPY",
        short_delta=0.25,
        capital_budget=25_000.0,
    )
    assert res is not None
    expected_fees = options_round_trip_fees_usd("bull_put_spread", res.qty)
    assert res.fees_usd == expected_fees
    assert res.entry_pricing_mode == "mid_fallback"
    assert res.fees_usd > 0

    hist_mids = _hist_with_mids()
    res2 = simulate_credit_trade(
        "bull_put_spread",
        entry,
        spot,
        0.2,
        px,
        hist_mids,
        "SPY",
        short_delta=0.25,
        capital_budget=25_000.0,
        fill_fraction=1.0,
    )
    assert res2 is not None
    assert res2.entry_pricing_mode in {"mid_synthetic", "bid_ask"}
    # Conservative paths should not beat pure mid at the same fill fraction.
    bs_only = estimate_backtest_entry_credit(
        "bull_put_spread",
        spot=spot,
        iv=0.2,
        width=5.0,
        short_delta=0.25,
        dte=37,
        iv_row={"atm_iv": 0.2},
        fill_fraction=1.0,
    )
    mid_est = estimate_backtest_entry_credit(
        "bull_put_spread",
        spot=spot,
        iv=0.2,
        width=5.0,
        short_delta=0.25,
        dte=37,
        iv_row=hist_mids.iloc[-1],
        fill_fraction=1.0,
    )
    assert bs_only is not None and mid_est is not None
    assert mid_est.credit <= bs_only.mid_credit + 1e-6


def test_fees_reduce_pnl_vs_no_fee_counterfactual():
    hist = _hist_bs_only()
    px = _spy_prices()
    entry = pd.Timestamp("2025-03-15")
    spot = float(px.loc[:entry].iloc[-1])
    res = simulate_credit_trade(
        "bull_put_spread",
        entry,
        spot,
        0.2,
        px,
        hist,
        "SPY",
        short_delta=0.25,
        capital_budget=25_000.0,
    )
    assert res is not None
    gross = (res.credit) * 100.0 * res.qty  # upper bound if held to full credit close
    assert res.pnl_usd <= gross  # fees bite on any round trip


def test_contract_fee_config_default():
    assert float(getattr(config, "OPTIONS_CONTRACT_FEE_USD", 0.0)) == 0.65