"""
Daily mark-to-market wealth path for the options research sleeve.

Uses the same BS / conservative quote rules as ``simulate_credit_trade`` for
open positions. Realized PnL is taken from closed trades on their exit dates.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

import config
from modules.options_backtest_pricing import conservative_debit_to_close
from modules.options_sleeve_backtest import (
    _intrinsic_close_cost,
    _mark_rate_and_div,
    approximate_structure_value,
    resolve_iv_on_or_before,
)
from modules.walkforward_metrics import (
    calculate_sharpe_ratio,
    calculate_sharpe_ratio_from_period_rf,
    ken_french_daily_rf_series,
    load_ken_french_rf_monthly,
    max_drawdown_from_wealth,
)


def _hold_dte() -> int:
    return int(getattr(config, "OPTIONS_BACKTEST_HOLD_DTE", 37))


def mark_debit_to_close_on_date(
    trade: pd.Series,
    as_of: pd.Timestamp,
    prices: pd.DataFrame,
    iv_history: pd.DataFrame,
) -> Optional[float]:
    """Debit to close one open trade at ``as_of`` (same rules as the sim loop)."""
    structure = trade["structure"]
    if structure in {"skip_low_iv", "skip_kill_switch"}:
        return None
    entry_date = pd.Timestamp(trade["entry_date"]).normalize()
    exit_date = pd.Timestamp(trade["exit_date"]).normalize()
    as_of = pd.Timestamp(as_of).normalize()
    if as_of < entry_date or as_of > exit_date:
        return None
    ticker = str(trade["ticker"]).upper()
    if ticker not in prices.columns:
        return None
    spot_series = prices[ticker].dropna()
    if as_of in spot_series.index:
        spot = float(spot_series.loc[as_of])
    else:
        prior = spot_series.loc[:as_of]
        if prior.empty:
            return None
        spot = float(prior.iloc[-1])

    entry_spot = float(trade["entry_spot"])
    short_delta = float(trade["short_delta"])
    width = float(trade["width"])
    credit = float(trade["credit"])
    expiry = entry_date + pd.Timedelta(days=_hold_dte())
    remaining = max((expiry - as_of).days, 0)
    if remaining <= 0:
        return _intrinsic_close_cost(
            structure,
            spot,
            width=width,
            short_delta=short_delta,
            entry_spot=entry_spot,
        )

    iv_hit = resolve_iv_on_or_before(iv_history, ticker, as_of)
    if iv_hit.row is None:
        return None
    mark_rate, mark_q = _mark_rate_and_div(iv_hit.row)
    mark_bs = approximate_structure_value(
        structure,
        spot,
        float(iv_hit.row["atm_iv"]),
        width=width,
        short_delta=short_delta,
        dte=remaining,
        rate=mark_rate,
        dividend_yield=mark_q,
    )
    mark_cons, _mode = conservative_debit_to_close(
        structure,
        spot=spot,
        iv=float(iv_hit.row["atm_iv"]),
        width=width,
        short_delta=short_delta,
        dte=remaining,
        iv_row=iv_hit.row,
        rate=mark_rate,
        dividend_yield=mark_q,
    )
    if mark_cons is not None and mark_cons > 0:
        return float(mark_cons)
    if mark_bs is not None and mark_bs > 0:
        return float(mark_bs)
    return float(credit)


def build_options_wealth_series(
    trades: pd.DataFrame,
    prices: pd.DataFrame,
    iv_history: pd.DataFrame,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    initial_capital: float,
) -> pd.Series:
    """
    End-of-day sleeve wealth: book capital + realized PnL + open unrealized.
    """
    if initial_capital <= 0:
        return pd.Series(dtype=float)
    prices = prices.copy()
    prices.index = pd.to_datetime(prices.index).normalize()
    start = pd.Timestamp(start).normalize()
    end = pd.Timestamp(end).normalize()
    calendar = prices.index[(prices.index >= start) & (prices.index <= end)]
    if calendar.empty or trades is None or trades.empty:
        return pd.Series([float(initial_capital)], index=calendar[:1] if len(calendar) else [start])

    df = trades.copy()
    df["entry_date"] = pd.to_datetime(df["entry_date"]).dt.normalize()
    df["exit_date"] = pd.to_datetime(df["exit_date"]).dt.normalize()
    required = {"entry_spot", "short_delta"}
    if not required <= set(df.columns):
        return pd.Series([float(initial_capital)], index=calendar)

    wealth_values: list[float] = []
    for dt in calendar:
        realized = float(
            df.loc[df["exit_date"] <= dt, "pnl_usd"].sum()
            if "pnl_usd" in df.columns
            else 0.0
        )
        open_mask = (df["entry_date"] <= dt) & (df["exit_date"] > dt)
        unrealized = 0.0
        for _, tr in df.loc[open_mask].iterrows():
            mark = mark_debit_to_close_on_date(tr, dt, prices, iv_history)
            if mark is None:
                continue
            unrealized += (float(tr["credit"]) - mark) * 100.0 * int(tr["qty"])
        wealth_values.append(float(initial_capital) + realized + unrealized)
    return pd.Series(wealth_values, index=calendar, dtype=float)


def summarize_options_mtm(
    wealth: pd.Series,
    *,
    initial_capital: float,
    fallback_annual_rf: float,
    rf_monthly: Optional[pd.Series] = None,
) -> dict[str, Any]:
    """Daily-frequency metrics from an options wealth level series."""
    if wealth is None or len(wealth) < 2:
        return {
            "sharpe_mtm": 0.0,
            "max_drawdown_mtm": 0.0,
            "total_return_mtm": 0.0,
            "ann_vol_mtm": 0.0,
            "return_frequency": "daily",
            "n_observations": 0,
            "risk_free_source_mtm": "flat_fallback",
            "final_value_mtm": float(initial_capital),
            "mtm_note": (
                "Ken French monthly RF forward-filled to trading days "
                "(equal compound split within each month)."
            ),
        }
    daily_rets = wealth.pct_change().dropna()
    ppy = 252.0
    tot = float(wealth.iloc[-1] / wealth.iloc[0] - 1.0)
    vol = float(daily_rets.std() * np.sqrt(ppy)) if len(daily_rets) else 0.0
    mdd = max_drawdown_from_wealth(wealth)
    rf_source = "flat_fallback"
    if rf_monthly is not None and len(rf_monthly):
        daily_rf, rf_source = ken_french_daily_rf_series(
            rf_monthly,
            daily_rets.index,
            fallback_annual=fallback_annual_rf,
        )
        sharpe = calculate_sharpe_ratio_from_period_rf(daily_rets, daily_rf, ppy)
    else:
        sharpe = calculate_sharpe_ratio(daily_rets, fallback_annual_rf, ppy)
    return {
        "sharpe_mtm": float(sharpe),
        "max_drawdown_mtm": float(mdd),
        "total_return_mtm": tot,
        "ann_vol_mtm": vol,
        "return_frequency": "daily",
        "n_observations": int(len(daily_rets)),
        "risk_free_source_mtm": rf_source,
        "final_value_mtm": float(wealth.iloc[-1]),
        "mtm_note": (
            "Ken French monthly RF forward-filled to trading days "
            "(equal compound split within each month)."
        ),
    }


def options_mtm_metrics_for_trades(
    trades: pd.DataFrame,
    prices: pd.DataFrame,
    iv_history: pd.DataFrame,
    *,
    window_start: str,
    window_end: str,
    initial_capital: float,
    fallback_annual_rf: float,
    rf_monthly: Optional[pd.Series] = None,
) -> dict[str, Any]:
    """Build wealth path and summarize MTM metrics for pack JSON."""
    if rf_monthly is None:
        rf_monthly = load_ken_french_rf_monthly()
    wealth = build_options_wealth_series(
        trades,
        prices,
        iv_history,
        start=pd.Timestamp(window_start),
        end=pd.Timestamp(window_end),
        initial_capital=initial_capital,
    )
    return summarize_options_mtm(
        wealth,
        initial_capital=initial_capital,
        fallback_annual_rf=fallback_annual_rf,
        rf_monthly=rf_monthly,
    )