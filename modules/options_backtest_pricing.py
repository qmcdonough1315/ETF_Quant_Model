"""
Research backtest fill realism: conservative multi-leg credit and per-contract fees.

Mirrors live ``options_orders`` packaging (sell@bid / buy@ask) when quote inputs
exist on the IV history row; otherwise falls back to Black–Scholes mid × fill fraction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional

import pandas as pd

import config
from modules.black_scholes_iv import black_scholes_price
from modules.options_orders import (
    OptionContractQuote,
    OrderLegSpec,
    estimate_package_credit,
    leg_conservative_price,
)
from modules.options_sleeve import Structure

PricingMode = Literal["bid_ask", "mid_synthetic", "mid_fallback"]

_OPTION_IV_QUOTE_COLS = (
    "call_mid",
    "put_mid",
    "call_bid",
    "call_ask",
    "put_bid",
    "put_ask",
    "call_strike",
    "put_strike",
)


@dataclass(frozen=True)
class BacktestCreditEstimate:
    """Per-share credit received at entry (positive)."""

    credit: float
    mid_credit: float
    entry_pricing_mode: PricingMode
    n_legs: int


def _otm_pct(short_delta: float) -> float:
    if abs(short_delta) >= 0.22:
        return float(getattr(config, "OPTIONS_BACKTEST_OTM_PCT_25D", 0.045))
    return float(getattr(config, "OPTIONS_BACKTEST_OTM_PCT_18D", 0.065))


def _half_spread_fraction() -> float:
    return float(getattr(config, "OPTIONS_RESEARCH_MID_HALF_SPREAD", 0.05))


def _strike_tol(spot: float) -> float:
    return max(0.05, 0.005 * float(spot))


def _num(row: Any, key: str) -> Optional[float]:
    if row is None:
        return None
    if isinstance(row, pd.Series):
        if key not in row.index:
            return None
        val = row[key]
    else:
        val = row.get(key)
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    if not pd.notna(out) or out <= 0:
        return None
    return out


def iv_row_has_quote_inputs(row: Any) -> bool:
    """True when Core3-style mids or bid/ask columns are present."""
    if row is None:
        return False
    for key in _OPTION_IV_QUOTE_COLS:
        if _num(row, key) is not None:
            return True
    return False


def row_has_explicit_bid_ask(row: Any) -> bool:
    for key in ("call_bid", "call_ask", "put_bid", "put_ask"):
        if _num(row, key) is not None:
            return True
    return False


def _synthetic_bid_ask(mid: float) -> tuple[float, float]:
    half = _half_spread_fraction()
    bid = max(mid * (1.0 - half), 0.01)
    ask = max(mid * (1.0 + half), bid + 0.01)
    return bid, ask


def _quote_from_iv_row(
    row: Any,
    *,
    right: str,
    strike: float,
    spot: float,
    bs_mid: float,
) -> tuple[OptionContractQuote, bool]:
    """
  Build a leg quote. Returns (quote, used_row_mids) where used_row_mids is True
  when stored mids/bids on the IV row contributed (not pure BS synthetic).
    """
    r = right.upper()
    tol = _strike_tol(spot)
    used_row = False
    bid = ask = mid = None
    if r == "C":
        row_k = _num(row, "call_strike")
        if row_k is not None and abs(row_k - strike) <= tol:
            bid = _num(row, "call_bid")
            ask = _num(row, "call_ask")
            mid = _num(row, "call_mid")
            if bid is not None or ask is not None or mid is not None:
                used_row = True
    elif r == "P":
        row_k = _num(row, "put_strike")
        if row_k is not None and abs(row_k - strike) <= tol:
            bid = _num(row, "put_bid")
            ask = _num(row, "put_ask")
            mid = _num(row, "put_mid")
            if bid is not None or ask is not None or mid is not None:
                used_row = True
    if mid is None and bid is not None and ask is not None:
        mid = 0.5 * (bid + ask)
    if mid is None and bs_mid > 0:
        mid = bs_mid
        bid, ask = _synthetic_bid_ask(mid)
    elif mid is not None:
        if bid is None or ask is None:
            syn_bid, syn_ask = _synthetic_bid_ask(mid)
            bid = bid if bid is not None else syn_bid
            ask = ask if ask is not None else syn_ask
    else:
        mid = max(bs_mid, 0.01)
        bid, ask = _synthetic_bid_ask(mid)
    sym = f"{r}{strike:.2f}"
    return (
        OptionContractQuote(
            symbol=sym,
            underlying="",
            expiration_date="1970-01-01",
            strike_price=float(strike),
            type="call" if r == "C" else "put",
            mid=float(mid),
            bid=float(bid) if bid is not None else None,
            ask=float(ask) if ask is not None else None,
        ),
        used_row,
    )


def _leg_bs_mid(
    spot: float,
    strike: float,
    t_years: float,
    iv: float,
    right: str,
    *,
    rate: float,
    dividend_yield: float,
) -> float:
    return float(
        black_scholes_price(
            spot,
            strike,
            t_years,
            rate,
            iv,
            "call" if right == "C" else "put",
            dividend_yield=dividend_yield,
        )
    )


def structure_entry_legs(
    structure: Structure,
    spot: float,
    *,
    width: float,
    short_delta: float,
) -> list[tuple[str, str, float]]:
    """(right, side, strike) tuples for entry: sell short / buy long."""
    otm = _otm_pct(short_delta)
    legs: list[tuple[str, str, float]] = []
    if structure in {"bull_put_spread", "iron_condor"}:
        short_k = spot * (1.0 - otm)
        long_k = short_k - width
        if long_k > 0:
            legs.append(("P", "sell", short_k))
            legs.append(("P", "buy", long_k))
    if structure in {"bear_call_spread", "iron_condor"}:
        short_k = spot * (1.0 + otm)
        long_k = short_k + width
        legs.append(("C", "sell", short_k))
        legs.append(("C", "buy", long_k))
    return legs


def structure_leg_count(structure: Structure) -> int:
    if structure == "iron_condor":
        return 4
    if structure in {"bull_put_spread", "bear_call_spread"}:
        return 2
    return 0


def options_round_trip_fees_usd(structure: Structure, qty: int) -> float:
    """Flat per-contract per-leg fee on open and close (assignment ignored v1)."""
    fee = float(getattr(config, "OPTIONS_CONTRACT_FEE_USD", 0.65))
    n_legs = structure_leg_count(structure)
    if n_legs <= 0 or qty <= 0:
        return 0.0
    return 2.0 * n_legs * int(qty) * fee


def estimate_backtest_entry_credit(
    structure: Structure,
    *,
    spot: float,
    iv: float,
    width: float,
    short_delta: float,
    dte: float,
    iv_row: Any,
    rate: float = 0.0,
    dividend_yield: float = 0.0,
    fill_fraction: Optional[float] = None,
) -> Optional[BacktestCreditEstimate]:
    if structure in {"skip_low_iv", "skip_kill_switch"}:
        return None
    if spot <= 0 or iv <= 0 or width <= 0 or dte <= 0:
        return None
    t = max(float(dte), 1.0) / 365.0
    leg_specs: list[OrderLegSpec] = []
    quotes: dict[str, OptionContractQuote] = {}
    used_row_mids = False
    has_bid_ask = row_has_explicit_bid_ask(iv_row)

    for right, side, strike in structure_entry_legs(
        structure, spot, width=width, short_delta=short_delta
    ):
        bs_mid = _leg_bs_mid(
            spot,
            strike,
            t,
            iv,
            right,
            rate=rate,
            dividend_yield=dividend_yield,
        )
        quote, row_hit = _quote_from_iv_row(
            iv_row,
            right=right,
            strike=strike,
            spot=spot,
            bs_mid=bs_mid,
        )
        used_row_mids = used_row_mids or row_hit
        sym = quote.symbol
        quotes[sym] = quote
        leg_specs.append(
            OrderLegSpec(
                symbol=sym,
                side=side,  # type: ignore[arg-type]
                position_intent="sell_to_open" if side == "sell" else "buy_to_open",
                ratio_qty=1,
                strike=float(strike),
                right=right,  # type: ignore[arg-type]
                mid=quote.mid,
                delta=None,
            )
        )

    mid_credit = estimate_package_credit(
        leg_specs, quotes, conservative_side=False
    )
    cons_credit = estimate_package_credit(
        leg_specs, quotes, conservative_side=True
    )
    if mid_credit is None or cons_credit is None:
        return None
    if cons_credit <= 0 or mid_credit <= 0:
        return None

    if fill_fraction is None:
        fill_fraction = float(getattr(config, "OPTIONS_FILL_CREDIT_FRACTION", 0.92))
    frac = min(max(float(fill_fraction), 0.5), 1.0)

    if has_bid_ask:
        mode: PricingMode = "bid_ask"
        credit = cons_credit * frac
    elif used_row_mids or iv_row_has_quote_inputs(iv_row):
        mode = "mid_synthetic"
        credit = cons_credit * frac
    else:
        mode = "mid_fallback"
        credit = mid_credit * frac

    return BacktestCreditEstimate(
        credit=float(credit),
        mid_credit=float(mid_credit),
        entry_pricing_mode=mode,
        n_legs=structure_leg_count(structure),
    )


def conservative_debit_to_close(
    structure: Structure,
    *,
    spot: float,
    iv: float,
    width: float,
    short_delta: float,
    dte: float,
    iv_row: Any,
    rate: float = 0.0,
    dividend_yield: float = 0.0,
) -> tuple[Optional[float], PricingMode]:
    """
    Debit per share to close (positive). Uses buy@ask on shorts, sell@bid on longs.
    """
    if structure in {"skip_low_iv", "skip_kill_switch"}:
        return None, "mid_fallback"
    t = max(float(dte), 1.0) / 365.0
    close_legs: list[OrderLegSpec] = []
    quotes: dict[str, OptionContractQuote] = {}
    used_row_mids = False
    has_bid_ask = row_has_explicit_bid_ask(iv_row)

    for right, entry_side, strike in structure_entry_legs(
        structure, spot, width=width, short_delta=short_delta
    ):
        close_side = "buy" if entry_side == "sell" else "sell"
        bs_mid = _leg_bs_mid(
            spot,
            strike,
            t,
            iv,
            right,
            rate=rate,
            dividend_yield=dividend_yield,
        )
        quote, row_hit = _quote_from_iv_row(
            iv_row,
            right=right,
            strike=strike,
            spot=spot,
            bs_mid=bs_mid,
        )
        used_row_mids = used_row_mids or row_hit
        sym = quote.symbol
        quotes[sym] = quote
        close_legs.append(
            OrderLegSpec(
                symbol=sym,
                side=close_side,  # type: ignore[arg-type]
                position_intent="buy_to_open" if close_side == "buy" else "sell_to_open",
                ratio_qty=1,
                strike=float(strike),
                right=right,  # type: ignore[arg-type]
                mid=quote.mid,
                delta=None,
            )
        )

    # Debit to close: pay to buy back shorts, receive for longs (conservative).
    debit = 0.0
    for leg in close_legs:
        quote = quotes[leg.symbol]
        px = leg_conservative_price(quote, leg.side)
        if px is None:
            px = leg.mid
        if px is None:
            return None, "mid_fallback"
        debit += px if leg.side == "buy" else -px

    if has_bid_ask:
        mode: PricingMode = "bid_ask"
    elif used_row_mids or iv_row_has_quote_inputs(iv_row):
        mode = "mid_synthetic"
    else:
        mode = "mid_fallback"
    return float(max(debit, 0.0)), mode