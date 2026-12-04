"""Enforce OPTIONS_MAX_SECTOR_MARGIN_PCT (12%) on propose / simulate / backtest."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from modules.options_orders import (
    OptionContractQuote,
    TradeProposal,
    TradeProposalSkip,
    preferred_width,
    propose_defined_risk_trade,
)
from modules.options_sleeve import max_name_margin_usd, max_sector_margin_usd

# Helpers added by the sector-cap change; import lazily so failures on main are
# assertion/TypeError style rather than collection ImportError only.
def _per_trade_margin_budget_usd(**kwargs):
    from modules.options_sleeve import per_trade_margin_budget_usd

    return per_trade_margin_budget_usd(**kwargs)


def _etf_sector(ticker: str):
    from modules.options_sleeve import etf_sector

    return etf_sector(ticker)
from modules.options_sleeve_backtest import (
    run_options_sleeve_backtest,
    simulate_credit_trade,
)


def _chain(underlying: str, spot: float) -> list[OptionContractQuote]:
    width = preferred_width(underlying, spot)
    short_put = float(round(spot * 0.96))
    long_put = short_put - width
    short_call = float(round(spot * 1.04))
    long_call = short_call + width
    legs: list[OptionContractQuote] = []
    for strike, mid, typ, delta in [
        (short_put, 2.0, "put", -0.25),
        (long_put, 1.0, "put", -0.12),
        (short_call, 2.0, "call", 0.25),
        (long_call, 1.0, "call", 0.12),
    ]:
        legs.append(
            OptionContractQuote(
                symbol=f"{underlying}{strike}{typ[0].upper()}",
                underlying=underlying,
                expiration_date="2026-12-18",
                strike_price=float(strike),
                type=typ,  # type: ignore[arg-type]
                mid=mid,
                bid=mid - 0.025,
                ask=mid + 0.025,
                delta=delta,
                open_interest=1000,
                tradable=True,
            )
        )
    return legs


AS_OF = datetime(2026, 11, 13, tzinfo=timezone.utc)


def test_per_trade_budget_is_name_cap_when_sector_has_room():
    # Naive min(name, sector, options_cap) would also equal name, but remaining
    # capacity must shrink once the sector is already loaded.
    assert _per_trade_margin_budget_usd(sector_margin_used_usd=0.0) == max_name_margin_usd()
    assert _per_trade_margin_budget_usd(
        sector_margin_used_usd=0.0
    ) < max_sector_margin_usd()
    near = _per_trade_margin_budget_usd(sector_margin_used_usd=5_500.0)
    assert near == max_sector_margin_usd() - 5_500.0
    assert near < max_name_margin_usd()
    assert _per_trade_margin_budget_usd(sector_margin_used_usd=6_000.0) == 0.0


def test_propose_skips_when_sector_cap_exhausted():
    """Name would clear the 2% name cap, but Technology sector is at 12%."""
    assert _etf_sector("QQQ") == "Technology"
    control = propose_defined_risk_trade(
        "QQQ",
        0.9,
        55.0,
        430.0,
        _chain("QQQ", 430.0),
        as_of=AS_OF,
        sector_margin_used_usd=0.0,
    )
    assert isinstance(control, TradeProposal)
    assert control.qty >= 1
    assert control.estimated_bp <= max_name_margin_usd() + 1e-6

    blocked = propose_defined_risk_trade(
        "QQQ",
        0.9,
        55.0,
        430.0,
        _chain("QQQ", 430.0),
        as_of=AS_OF,
        sector_margin_used_usd=max_sector_margin_usd(),
    )
    assert isinstance(blocked, TradeProposalSkip)
    assert "capital budget" in blocked.reason.lower()


def test_propose_sizes_down_to_remaining_sector_capacity():
    control = propose_defined_risk_trade(
        "QQQ",
        0.9,
        55.0,
        430.0,
        _chain("QQQ", 430.0),
        as_of=AS_OF,
        sector_margin_used_usd=0.0,
    )
    assert isinstance(control, TradeProposal)

    room = 500.0
    used = max_sector_margin_usd() - room
    sized = propose_defined_risk_trade(
        "QQQ",
        0.9,
        55.0,
        430.0,
        _chain("QQQ", 430.0),
        as_of=AS_OF,
        sector_margin_used_usd=used,
    )
    assert isinstance(sized, TradeProposal)
    assert sized.qty < control.qty
    assert sized.estimated_bp <= room + 1e-6


def test_propose_control_matches_name_cap_sizing_with_sector_room():
    with_room = propose_defined_risk_trade(
        "SPY",
        0.9,
        55.0,
        500.0,
        _chain("SPY", 500.0),
        as_of=AS_OF,
        sector_margin_used_usd=0.0,
    )
    # Explicit name-cap budget (pre-sector behavior when room remains).
    explicit = propose_defined_risk_trade(
        "SPY",
        0.9,
        55.0,
        500.0,
        _chain("SPY", 500.0),
        as_of=AS_OF,
        capital_budget_usd=max_name_margin_usd(),
    )
    assert isinstance(with_room, TradeProposal)
    assert isinstance(explicit, TradeProposal)
    assert with_room.qty == explicit.qty
    assert with_room.estimated_bp == explicit.estimated_bp


def _sim_fixtures(ticker: str = "QQQ") -> tuple[pd.DataFrame, pd.Series, pd.Timestamp, float]:
    dates = pd.bdate_range("2025-01-02", periods=160)
    rows = []
    for i, d in enumerate(dates):
        rows.append(
            {
                "as_of_date": d,
                "ticker": ticker,
                "atm_iv": 0.20 + 0.02 * abs(np.sin(i / 9.0)),
                "spot": 100.0 + i * 0.1,
            }
        )
    hist = pd.DataFrame(rows)
    px = pd.Series(100.0 + np.arange(len(dates)) * 0.1, index=dates, name=ticker)
    entry = pd.Timestamp("2025-02-03")
    spot = float(px.loc[:entry].iloc[-1])
    return hist, px, entry, spot


def test_simulate_skips_when_sector_cap_exhausted_and_budget_none():
    hist, px, entry, spot = _sim_fixtures("QQQ")
    control = simulate_credit_trade(
        "bull_put_spread",
        entry,
        spot,
        0.2,
        px,
        hist,
        "QQQ",
        short_delta=0.25,
        capital_budget=None,
        sector_margin_used_usd=0.0,
    )
    assert control is not None and control.qty >= 1

    blocked = simulate_credit_trade(
        "bull_put_spread",
        entry,
        spot,
        0.2,
        px,
        hist,
        "QQQ",
        short_delta=0.25,
        capital_budget=None,
        sector_margin_used_usd=max_sector_margin_usd(),
    )
    assert blocked is None


def test_simulate_sizes_down_when_sector_nearly_full_budget_none():
    hist, px, entry, spot = _sim_fixtures("QQQ")
    control = simulate_credit_trade(
        "bull_put_spread",
        entry,
        spot,
        0.2,
        px,
        hist,
        "QQQ",
        short_delta=0.25,
        capital_budget=None,
        sector_margin_used_usd=0.0,
    )
    assert control is not None

    room = 500.0
    sized = simulate_credit_trade(
        "bull_put_spread",
        entry,
        spot,
        0.2,
        px,
        hist,
        "QQQ",
        short_delta=0.25,
        capital_budget=None,
        sector_margin_used_usd=max_sector_margin_usd() - room,
    )
    assert sized is not None
    assert sized.qty < control.qty
    assert sized.max_loss_usd <= room + 1e-6


def _runner_iv_and_prices() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Technology peers QQQ+XLK share a sector; SPY is a different sector."""
    dates = pd.bdate_range("2024-09-01", periods=200)
    rows = []
    for ticker in ("SPY", "QQQ", "XLK"):
        for i, d in enumerate(dates):
            # Elevated IV so phase1 IVR gate clears after lookback fills.
            rows.append(
                {
                    "as_of_date": d,
                    "ticker": ticker,
                    "atm_iv": 0.35 + 0.05 * abs(np.sin(i / 11.0)),
                    "spot": 100.0 + i * 0.05,
                }
            )
    hist = pd.DataFrame(rows)
    idx = np.arange(len(dates))
    # Mild down-drift so composites differ but credits stay positive.
    prices = pd.DataFrame(
        {
            "SPY": 500 + idx * 0.05,
            "QQQ": 430 + idx * 0.04,
            "XLK": 200 + idx * 0.03,
            "IWM": 200 + idx * 0.02,
            "XLF": 40 + idx * 0.01,
            "XLE": 85 + idx * 0.01,
            "XLV": 140 + idx * 0.01,
            "XLI": 115 + idx * 0.01,
            "XLY": 170 + idx * 0.01,
            "XLP": 75 + idx * 0.005,
            "XLU": 68 + idx * 0.005,
            "XLB": 88 + idx * 0.01,
            "XLRE": 42 + idx * 0.005,
            "XLC": 78 + idx * 0.01,
        },
        index=dates,
    )
    return hist, prices


def test_run_backtest_enforces_sector_cap_on_per_trade_budget_path(monkeypatch):
    """
    Runner always passes capital_budget=per_trade_budget into simulate.
    With QQQ+XLK both Technology, concurrent open margin must stay ≤ sector cap.
    """
    import config

    # Shrink sector cap so two name-cap trades in Technology cannot both fit.
    monkeypatch.setattr(config, "OPTIONS_MAX_SECTOR_MARGIN_PCT", 0.03)  # $1,500 of $50k
    # Keep name cap at $2,000 so sector is the binding aggregate.
    monkeypatch.setattr(config, "OPTIONS_MAX_NAME_MARGIN_PCT", 0.02)

    hist, prices = _runner_iv_and_prices()
    result = run_options_sleeve_backtest(
        hist,
        prices,
        start="2025-01-01",
        end="2025-06-30",
        universe=["QQQ", "XLK"],
        mode="naive_short_put",
        regime_gate="off",
        capital_usd=None,
    )
    assert not result.trades.empty

    # Reconstruct open margin by sector over time; never exceed sector cap.
    sector_cap = max_sector_margin_usd()
    events: list[tuple[pd.Timestamp, int, float]] = []
    for _, row in result.trades.iterrows():
        events.append((pd.Timestamp(row["entry_date"]), 1, float(row["max_loss_usd"])))
        events.append((pd.Timestamp(row["exit_date"]), -1, float(row["max_loss_usd"])))
    # Free on exit date before new entries that day (matches runner).
    events.sort(key=lambda x: (x[0], x[1]))  # -1 exits before +1 entries

    open_margin = 0.0
    peak = 0.0
    for _, direction, margin in events:
        open_margin += direction * margin
        peak = max(peak, open_margin)
        assert open_margin <= sector_cap + 1e-6, (
            f"open Technology margin {open_margin} exceeded sector cap {sector_cap}"
        )
    # Sector must actually bind vs stacking two full name caps.
    assert peak <= sector_cap + 1e-6
    assert peak < 2 * max_name_margin_usd()


def test_run_backtest_control_name_cap_when_sectors_differ(monkeypatch):
    """SPY and QQQ are different sectors — each can use a full name cap."""
    import config

    monkeypatch.setattr(config, "OPTIONS_MAX_SECTOR_MARGIN_PCT", 0.12)
    monkeypatch.setattr(config, "OPTIONS_MAX_NAME_MARGIN_PCT", 0.02)

    hist, prices = _runner_iv_and_prices()
    result = run_options_sleeve_backtest(
        hist,
        prices,
        start="2025-01-01",
        end="2025-03-31",
        universe=["SPY", "QQQ"],
        mode="naive_short_put",
        regime_gate="off",
        capital_usd=None,
    )
    assert not result.trades.empty
    # Same entry date across sectors should both clear name-cap sizing.
    by_entry = result.trades.groupby("entry_date")
    multi = [g for _, g in by_entry if set(g["ticker"]) >= {"SPY", "QQQ"}]
    assert multi, "expected at least one month with both SPY and QQQ trades"
    row = multi[0]
    for _, t in row.iterrows():
        assert float(t["max_loss_usd"]) <= max_name_margin_usd() + 1e-6
