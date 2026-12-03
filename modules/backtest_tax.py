"""
Research TLH / after-tax helpers (ETF leg only).

Pure functions extracted from the paper DCA/TLH ledger so walk-forward research
can reuse the same decision rules on historical dates without Alpaca or
Supabase. Pack default keeps tax_model off; --with-tlh enables the schema path.

Assumption constants only — not legal or tax advice.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import pandas as pd

import config

TAX_MODELS = ("off", "on")
TAX_SCENARIOS = ("federal_only", "federal_plus_state")

# Federal-only hero defaults (Quinn 2026-12-03). Effective research rates.
DEFAULT_FEDERAL_LT = 0.238
DEFAULT_FEDERAL_ST = 0.408
# Optional later scenario only — never fold into hero without pack label.
DEFAULT_STATE_RATE_EXAMPLE = 0.0575  # e.g. VA

DISCLAIMER = (
    "Research tax assumptions only — not legal or tax advice. "
    "v1 after-tax applies to the ETF leg; options stay pre-tax."
)

# Substantially identical peers for wash-sale awareness (mirrors paper ledger).
SUBSTANTIALLY_IDENTICAL: dict[str, list[str]] = {
    "SPY": ["IVV", "VOO", "SPLG", "VV"],
    "IVV": ["SPY", "VOO", "SPLG", "VV"],
    "VOO": ["SPY", "IVV", "SPLG", "VV"],
    "QQQ": ["QQQM", "ONEQ"],
    "QQQM": ["QQQ", "ONEQ"],
    "IWM": ["VTWO", "SCHA"],
    "VTWO": ["IWM", "SCHA"],
    "IJH": ["MDY", "IVOO"],
    "MDY": ["IJH", "IVOO"],
    "EFA": ["IEFA", "VEA", "IDEV"],
    "IEFA": ["EFA", "VEA", "IDEV"],
    "VEA": ["EFA", "IEFA", "IDEV"],
    "EEM": ["IEMG", "VWO"],
    "IEMG": ["EEM", "VWO"],
    "VWO": ["EEM", "IEMG"],
    "AGG": ["BND", "FBND"],
    "BND": ["AGG", "FBND"],
    "GLD": ["IAUM", "IAU", "GLDM"],
    "IAUM": ["GLD", "IAU", "GLDM"],
    "HYG": ["JNK", "SJNK"],
    "LQD": ["VCIT", "USIG"],
}

# Exit reasons aligned with modules/paper_portfolio.py
EXIT_TLH_NO_ALLOC = "tlh_exit_no_allocation"
EXIT_TLH_ROTATE = "tlh_rotate"
EXIT_GAIN_OFFSET = "gain_offset_by_harvested_losses"
EXIT_LTCG_NO_ALLOC = "ltcg_exit_no_allocation"


@dataclass(frozen=True)
class TaxRates:
    """Effective research rates for a labeled scenario."""

    long_term: float
    short_term: float
    scenario: str
    federal_long_term: float
    federal_short_term: float
    state_rate: Optional[float] = None
    disclaimer: str = DISCLAIMER


def resolve_tax_model(model: Optional[str] = None, *, with_tlh: bool = False) -> str:
    """
    on | off. Pack --with-tlh forces on; otherwise config / explicit model.
    Default remains off so HOLD_OUT stays a pre-tax report card.
    """
    if with_tlh:
        return "on"
    raw = (model if model is not None else getattr(config, "RESEARCH_TAX_MODEL", "off"))
    key = str(raw).strip().lower().replace("-", "_")
    if key not in TAX_MODELS:
        raise ValueError(f"Unknown tax_model={raw!r}; expected one of {TAX_MODELS}")
    return key


def resolve_tax_scenario(scenario: Optional[str] = None) -> str:
    raw = (
        scenario
        if scenario is not None
        else getattr(config, "RESEARCH_TAX_SCENARIO", "federal_only")
    )
    key = str(raw).strip().lower().replace("-", "_")
    if key not in TAX_SCENARIOS:
        raise ValueError(f"Unknown tax_scenario={raw!r}; expected one of {TAX_SCENARIOS}")
    return key


def build_tax_rates(
    *,
    scenario: Optional[str] = None,
    federal_lt: Optional[float] = None,
    federal_st: Optional[float] = None,
    state_rate: Optional[float] = None,
) -> TaxRates:
    scen = resolve_tax_scenario(scenario)
    fed_lt = float(
        federal_lt
        if federal_lt is not None
        else getattr(config, "RESEARCH_TAX_LT_FEDERAL", DEFAULT_FEDERAL_LT)
    )
    fed_st = float(
        federal_st
        if federal_st is not None
        else getattr(config, "RESEARCH_TAX_ST_FEDERAL", DEFAULT_FEDERAL_ST)
    )
    state = float(
        state_rate
        if state_rate is not None
        else getattr(config, "RESEARCH_TAX_STATE_RATE", DEFAULT_STATE_RATE_EXAMPLE)
    )
    if scen == "federal_plus_state":
        return TaxRates(
            long_term=fed_lt + state,
            short_term=fed_st + state,
            scenario=scen,
            federal_long_term=fed_lt,
            federal_short_term=fed_st,
            state_rate=state,
        )
    return TaxRates(
        long_term=fed_lt,
        short_term=fed_st,
        scenario=scen,
        federal_long_term=fed_lt,
        federal_short_term=fed_st,
        state_rate=None,
    )


def tax_rate_assumptions(
    *,
    tax_model: Optional[str] = None,
    tax_scenario: Optional[str] = None,
    with_tlh: bool = False,
) -> dict[str, Any]:
    """Pack / research_card assumptions.tax_* block (federal-only hero default)."""
    model = resolve_tax_model(tax_model, with_tlh=with_tlh)
    rates = build_tax_rates(scenario=tax_scenario)
    return {
        "tax_model": model,
        "tax_scenario": rates.scenario,
        "tax_rates": {
            "long_term": rates.long_term,
            "short_term": rates.short_term,
            "federal_long_term": rates.federal_long_term,
            "federal_short_term": rates.federal_short_term,
            "state_rate": rates.state_rate,
            "basis": "federal_only_effective" if rates.scenario == "federal_only" else "federal_plus_state",
            "scope": "etf_leg_only",
            "options_tax": "excluded_v1_pre_tax",
            "disclaimer": DISCLAIMER,
        },
        "with_tlh": model == "on",
        "note": (
            "Hero TLH rates are federal-only (LT 23.8%, ST 40.8%). "
            "State add-on is tax_scenario=federal_plus_state only. "
            f"{DISCLAIMER}"
        ),
    }


def identical_set(
    ticker: str,
    identical_map: Optional[Mapping[str, Sequence[str]]] = None,
) -> set[str]:
    mapping = identical_map if identical_map is not None else SUBSTANTIALLY_IDENTICAL
    t = str(ticker).upper()
    peers = mapping.get(t, [])
    return {t, *[str(x).upper() for x in peers]}


def holding_period_days(opened_on: Any, as_of: Any) -> int:
    opened = pd.Timestamp(opened_on).normalize()
    as_ts = pd.Timestamp(as_of).normalize()
    return int((as_ts - opened).days)


def is_long_term(hold_days: int, *, long_term_days: Optional[int] = None) -> bool:
    threshold = int(
        long_term_days
        if long_term_days is not None
        else getattr(config, "LONG_TERM_DAYS", 365)
    )
    return int(hold_days) >= threshold


def unrealized_pnl(shares: float, cost_per_share: float, price: float) -> float:
    return float(shares) * float(price) - float(shares) * float(cost_per_share)


def is_wash_restricted(
    wash: Mapping[str, Any],
    ticker: str,
    as_of: Any,
    *,
    wash_sale_days: Optional[int] = None,
    identical_map: Optional[Mapping[str, Sequence[str]]] = None,
) -> bool:
    """True if ticker or a substantially identical peer was sold inside the wash window."""
    window = int(
        wash_sale_days
        if wash_sale_days is not None
        else getattr(config, "WASH_SALE_DAYS", 30)
    )
    as_ts = pd.Timestamp(as_of).normalize()
    for banned in identical_set(ticker, identical_map):
        sold_on = wash.get(banned)
        if sold_on is None:
            # Also accept lowercase keys from loose dicts.
            sold_on = wash.get(banned.lower())
        if sold_on is None:
            continue
        age = (as_ts - pd.Timestamp(sold_on).normalize()).days
        if age < window:
            return True
    return False


def active_wash_restricted_tickers(
    wash: Mapping[str, Any],
    as_of: Any,
    *,
    wash_sale_days: Optional[int] = None,
    include_identicals: bool = True,
    identical_map: Optional[Mapping[str, Sequence[str]]] = None,
) -> list[str]:
    """Tickers blocked by an active wash-sale window (optionally expanding peers)."""
    window = int(
        wash_sale_days
        if wash_sale_days is not None
        else getattr(config, "WASH_SALE_DAYS", 30)
    )
    as_ts = pd.Timestamp(as_of).normalize()
    banned: set[str] = set()
    for ticker, sold_on in wash.items():
        if sold_on is None:
            continue
        age = (as_ts - pd.Timestamp(sold_on).normalize()).days
        if age < window:
            if include_identicals:
                banned |= identical_set(str(ticker), identical_map)
            else:
                banned.add(str(ticker).upper())
    return sorted(banned)


def sort_lots_least_gain_first(
    lots: Sequence[Mapping[str, Any]],
    price_by_ticker: Mapping[str, float],
) -> list[dict[str, Any]]:
    """
    Tax-aware sell order: least unrealized $ gain first (HIFO at a common mark).
    Each lot mapping needs: ticker, shares, cost_per_share, opened_on; optional id.
    """

    def key(lot: Mapping[str, Any]) -> tuple[float, float, str, str]:
        ticker = str(lot["ticker"]).upper()
        px = price_by_ticker.get(ticker)
        if px is None or px != px:  # NaN
            return (float("inf"), 0.0, str(lot.get("opened_on", "")), str(lot.get("id", "")))
        pnl = unrealized_pnl(float(lot["shares"]), float(lot["cost_per_share"]), float(px))
        opened = pd.Timestamp(lot["opened_on"]).strftime("%Y-%m-%d")
        return (pnl, -float(lot["cost_per_share"]), opened, str(lot.get("id", "")))

    return [dict(lot) for lot in sorted(lots, key=key)]


def decide_lot_exit(
    *,
    hold_days: int,
    unrealized_pnl_usd: float,
    still_allocated: bool,
    cum_realized_gains: float,
    cum_realized_losses: float,
    min_hold_days: Optional[int] = None,
    long_term_days: Optional[int] = None,
) -> Optional[str]:
    """
    Pure TLH / tax-aware exit decision for one factor lot.

    Returns an exit reason string, or None to keep holding.
    Does not choose substitutes or execute trades (no Alpaca).
    """
    min_hold = int(
        min_hold_days
        if min_hold_days is not None
        else getattr(config, "MIN_HOLD_DAYS", 91)
    )
    lt_days = int(
        long_term_days
        if long_term_days is not None
        else getattr(config, "LONG_TERM_DAYS", 365)
    )
    if hold_days < min_hold:
        return None

    pnl = float(unrealized_pnl_usd)
    if pnl < 0:
        if not still_allocated:
            return EXIT_TLH_NO_ALLOC
        return EXIT_TLH_ROTATE

    if hold_days < lt_days:
        offset = max(0.0, float(cum_realized_losses) - float(cum_realized_gains))
        if (not still_allocated) and pnl > 0 and offset >= pnl:
            return EXIT_GAIN_OFFSET
        return None

    if not still_allocated:
        return EXIT_LTCG_NO_ALLOC
    return None


def federal_rate_for_hold(
    hold_days: int,
    rates: TaxRates,
    *,
    long_term_days: Optional[int] = None,
) -> float:
    """Pick LT vs ST effective rate for a holding period under the scenario."""
    if is_long_term(hold_days, long_term_days=long_term_days):
        return float(rates.long_term)
    return float(rates.short_term)


def estimated_tax_benefit_on_loss(
    loss_usd: float,
    hold_days: int,
    rates: TaxRates,
    *,
    long_term_days: Optional[int] = None,
) -> float:
    """
    Rough research tax benefit from realizing a loss (positive = savings).
    Gains return 0. Not a complete Form 8949 model.
    """
    loss = float(loss_usd)
    if loss >= 0:
        return 0.0
    rate = federal_rate_for_hold(hold_days, rates, long_term_days=long_term_days)
    return abs(loss) * rate


def after_tax_block(
    *,
    tax_model: Optional[str] = None,
    tax_scenario: Optional[str] = None,
    with_tlh: bool = False,
    after_tax_return: Optional[float] = None,
    tax_drag_cumulative: Optional[float] = None,
) -> dict[str, Any]:
    """
    Nullable ETF-leg after_tax payload for period JSON.

    Default (tax_model off): status pre_tax_default; metrics null.
    tax_model on without a filled sim: status enabled_pending_sim (scaffold).
    """
    model = resolve_tax_model(tax_model, with_tlh=with_tlh)
    rates = build_tax_rates(scenario=tax_scenario)
    if model == "off":
        status = "pre_tax_default"
        note = (
            "Research card headline remains pre-tax. "
            "Enable with pack --with-tlh (ETF leg only). "
            f"{DISCLAIMER}"
        )
    elif after_tax_return is None:
        status = "enabled_pending_sim"
        note = (
            "TLH path enabled in assumptions; lot-level walk-forward after-tax "
            "metrics not filled in this pack run. "
            f"{DISCLAIMER}"
        )
    else:
        status = "ok"
        note = DISCLAIMER
    return {
        "status": status,
        "tax_model": model,
        "tax_scenario": rates.scenario,
        "after_tax_return": after_tax_return,
        "tax_drag_cumulative": tax_drag_cumulative,
        "tax_rates": {
            "long_term": rates.long_term,
            "short_term": rates.short_term,
            "basis": "federal_only_effective" if rates.scenario == "federal_only" else "federal_plus_state",
        },
        "scope": "etf_leg_only",
        "options_tax": "excluded_v1_pre_tax",
        "disclaimer": DISCLAIMER,
        "note": note,
    }


def tax_assumptions_for_pack(
    *,
    tax_model: Optional[str] = None,
    tax_scenario: Optional[str] = None,
    with_tlh: bool = False,
) -> dict[str, Any]:
    """Flattened keys merged into research_assumptions()."""
    block = tax_rate_assumptions(
        tax_model=tax_model,
        tax_scenario=tax_scenario,
        with_tlh=with_tlh,
    )
    return {
        "tax_model": block["tax_model"],
        "tax_scenario": block["tax_scenario"],
        "tax_rates": block["tax_rates"],
        "with_tlh": block["with_tlh"],
        "tax_note": block["note"],
    }
