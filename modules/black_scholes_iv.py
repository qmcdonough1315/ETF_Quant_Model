"""
Black–Scholes implied volatility from option mid prices.

Used to bootstrap IV Rank from ThetaData free-tier EOD quotes (raw prices only).

``dividend_yield`` defaults to 0 so existing prices and IVs stay the same.
Pass a continuous dividend yield to use the Merton form. ``rate_on_or_before``
picks a funding rate from a date map without reading a print after the quote.
"""

from __future__ import annotations

import math
from datetime import date, datetime
from typing import Literal, Mapping, Optional

Right = Literal["call", "put", "C", "P", "CALL", "PUT"]


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _d1(
    spot: float,
    strike: float,
    time_years: float,
    rate: float,
    vol: float,
    dividend_yield: float,
) -> float:
    sqrt_t = math.sqrt(time_years)
    return (
        math.log(spot / strike)
        + (rate - dividend_yield + 0.5 * vol * vol) * time_years
    ) / (vol * sqrt_t)


def black_scholes_price(
    spot: float,
    strike: float,
    time_years: float,
    rate: float,
    vol: float,
    right: Right,
    *,
    dividend_yield: float = 0.0,
) -> float:
    """European Black–Scholes–Merton price.

    ``dividend_yield`` is a continuous yield. The default 0 leaves the
    previous (no-dividend) formula unchanged.
    """
    if spot <= 0 or strike <= 0 or time_years <= 0 or vol <= 0:
        return float("nan")
    sqrt_t = math.sqrt(time_years)
    d1 = _d1(spot, strike, time_years, rate, vol, dividend_yield)
    d2 = d1 - vol * sqrt_t
    growth = math.exp(-dividend_yield * time_years)
    discount_strike = strike * math.exp(-rate * time_years)
    r = str(right).upper()
    if r in {"C", "CALL"}:
        return spot * growth * _norm_cdf(d1) - discount_strike * _norm_cdf(d2)
    if r in {"P", "PUT"}:
        return discount_strike * _norm_cdf(-d2) - spot * growth * _norm_cdf(-d1)
    return float("nan")


def rate_on_or_before(
    rate_by_date: Mapping[date, float],
    as_of: date,
    *,
    default: float = 0.0,
) -> float:
    """Latest rate whose observation date is on or before ``as_of``.

    Later observations are ignored, so a quote never sees a future print.
    ``default`` is used when the map is empty or every observation is after
    ``as_of``. Keys may be ``date`` or ``datetime``; other keys are skipped.
    """
    if isinstance(as_of, datetime):
        as_of = as_of.date()
    best_day: Optional[date] = None
    best_rate: Optional[float] = None
    for raw_day, raw_rate in rate_by_date.items():
        if isinstance(raw_day, datetime):
            obs = raw_day.date()
        elif isinstance(raw_day, date):
            obs = raw_day
        else:
            continue
        if obs > as_of:
            continue
        try:
            value = float(raw_rate)
        except (TypeError, ValueError):
            continue
        if value != value or value == float("inf") or value == float("-inf"):
            continue
        if best_day is None or obs > best_day:
            best_day = obs
            best_rate = value
    if best_rate is None:
        return float(default)
    return best_rate


def implied_volatility(
    price: float,
    spot: float,
    strike: float,
    time_years: float,
    right: Right,
    rate: float = 0.0,
    *,
    dividend_yield: float = 0.0,
    initial_vol: float = 0.2,
    tol: float = 1e-6,
    max_iter: int = 100,
) -> Optional[float]:
    """
    Newton–Raphson IV; falls back to bisection if vega is tiny.
    Returns annualized vol (e.g. 0.18 = 18%), or None if unsolvable.

    ``dividend_yield`` defaults to 0. The same price, spot, strike, time, and
    rate then recover the same vol as before the argument existed.
    """
    if not (
        price > 0
        and spot > 0
        and strike > 0
        and time_years > 0
        and math.isfinite(price)
        and math.isfinite(spot)
        and math.isfinite(strike)
    ):
        return None

    def _model(vol: float) -> float:
        return black_scholes_price(
            spot,
            strike,
            time_years,
            rate,
            vol,
            right,
            dividend_yield=dividend_yield,
        )

    # Intrinsic floor — mid below intrinsic is not invertible under BS.
    r = str(right).upper()
    growth = math.exp(-dividend_yield * time_years)
    discounted_spot = spot * growth
    discounted_k = strike * math.exp(-rate * time_years)
    if r in {"C", "CALL"}:
        intrinsic = max(discounted_spot - discounted_k, 0.0)
    else:
        intrinsic = max(discounted_k - discounted_spot, 0.0)
    if price < intrinsic * 0.999:
        return None

    vol = max(initial_vol, 1e-4)
    for _ in range(max_iter):
        model = _model(vol)
        if not math.isfinite(model):
            break
        diff = model - price
        if abs(diff) < tol:
            return float(vol)
        sqrt_t = math.sqrt(time_years)
        d1 = _d1(spot, strike, time_years, rate, vol, dividend_yield)
        vega = discounted_spot * _norm_pdf(d1) * sqrt_t
        if vega < 1e-12:
            break
        vol = max(vol - diff / vega, 1e-6)
        if vol > 5.0:
            vol = 5.0

    # Bisection fallback
    lo, hi = 1e-6, 5.0
    flo = _model(lo) - price
    fhi = _model(hi) - price
    if not (math.isfinite(flo) and math.isfinite(fhi)) or flo * fhi > 0:
        return None
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        fmid = _model(mid) - price
        if abs(fmid) < tol:
            return float(mid)
        if flo * fmid <= 0:
            hi, fhi = mid, fmid
        else:
            lo, flo = mid, fmid
    return float(0.5 * (lo + hi))


def mid_price(bid: Optional[float], ask: Optional[float], close: Optional[float] = None) -> Optional[float]:
    if bid is not None and ask is not None and bid > 0 and ask > 0 and ask >= bid:
        return 0.5 * (float(bid) + float(ask))
    if close is not None and close > 0:
        return float(close)
    if bid is not None and bid > 0:
        return float(bid)
    if ask is not None and ask > 0:
        return float(ask)
    return None
