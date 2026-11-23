import math
from datetime import date, datetime, timedelta

from modules.black_scholes_iv import (
    _norm_cdf,
    black_scholes_price,
    implied_volatility,
    mid_price,
    rate_on_or_before,
)
from modules.options_composite import normalize_phase1_composites
from modules.iv_rank import iv_rank_from_series
import pandas as pd


def test_iv_round_trip_call():
    spot, strike, t, rate, vol = 100.0, 100.0, 30 / 365.0, 0.0, 0.25
    px = black_scholes_price(spot, strike, t, rate, vol, "call")
    recovered = implied_volatility(px, spot, strike, t, "call", rate=rate)
    assert recovered is not None
    assert abs(recovered - vol) < 1e-4


def test_iv_round_trip_put():
    spot, strike, t, rate, vol = 100.0, 100.0, 30 / 365.0, 0.01, 0.18
    px = black_scholes_price(spot, strike, t, rate, vol, "put")
    recovered = implied_volatility(px, spot, strike, t, "put", rate=rate)
    assert recovered is not None
    assert abs(recovered - vol) < 1e-4


def test_mid_prefers_bid_ask():
    assert mid_price(1.0, 1.2, 9.0) == 1.1
    assert mid_price(None, None, 2.5) == 2.5


def test_iv_rank_basic():
    s = pd.Series([0.10, 0.20, 0.30])
    assert abs(iv_rank_from_series(s, current_iv=0.20) - 50.0) < 1e-9


def test_normalize_phase1_composites_zscore():
    raw = {"SPY": 0.10, "QQQ": 0.20, "IWM": 0.00, "XLK": 0.15}
    # Restrict universe to these four for a deterministic test.
    out = normalize_phase1_composites(raw, universe=list(raw.keys()))
    assert set(out) == set(raw)
    mean = sum(out.values()) / len(out)
    assert abs(mean) < 1e-9
    assert out["QQQ"] > out["IWM"]


def test_normalize_requires_cross_section():
    assert normalize_phase1_composites({"SPY": 0.1}, universe=["SPY"]) == {}


def _legacy_price(spot, strike, t, rate, vol, right):
    """Pre-dividend formula, so the default path can be checked exactly."""
    sqrt_t = math.sqrt(t)
    d1 = (math.log(spot / strike) + (rate + 0.5 * vol * vol) * t) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t
    disc_k = strike * math.exp(-rate * t)
    if right == "call":
        return spot * _norm_cdf(d1) - disc_k * _norm_cdf(d2)
    return disc_k * _norm_cdf(-d2) - spot * _norm_cdf(-d1)


def test_default_dividend_yield_matches_legacy_price_and_iv():
    spot, strike, t, rate, vol = 100.0, 105.0, 30 / 365.0, 0.03, 0.22
    for right in ("call", "put"):
        legacy = _legacy_price(spot, strike, t, rate, vol, right)
        omitted = black_scholes_price(spot, strike, t, rate, vol, right)
        explicit = black_scholes_price(
            spot, strike, t, rate, vol, right, dividend_yield=0.0
        )
        assert omitted == legacy
        assert explicit == legacy
        iv_omitted = implied_volatility(legacy, spot, strike, t, right, rate=rate)
        iv_explicit = implied_volatility(
            legacy, spot, strike, t, right, rate=rate, dividend_yield=0.0
        )
        assert iv_omitted == iv_explicit
        assert abs(iv_omitted - vol) < 1e-4


def test_dividend_yield_round_trips_and_moves_price():
    spot, strike, t, rate, vol, q = 100.0, 100.0, 30 / 365.0, 0.01, 0.2, 0.02
    call_q = black_scholes_price(
        spot, strike, t, rate, vol, "call", dividend_yield=q
    )
    put_q = black_scholes_price(
        spot, strike, t, rate, vol, "put", dividend_yield=q
    )
    assert call_q < black_scholes_price(spot, strike, t, rate, vol, "call")
    assert put_q > black_scholes_price(spot, strike, t, rate, vol, "put")
    call_iv = implied_volatility(
        call_q, spot, strike, t, "call", rate=rate, dividend_yield=q
    )
    put_iv = implied_volatility(
        put_q, spot, strike, t, "put", rate=rate, dividend_yield=q
    )
    assert call_iv is not None and abs(call_iv - vol) < 1e-4
    assert put_iv is not None and abs(put_iv - vol) < 1e-4


def test_zero_rate_skews_call_iv_up_and_put_iv_down():
    """A price struck at a positive rate, inverted at r=0, biases call IV up."""
    spot, strike, t, vol, true_rate = 100.0, 100.0, 30 / 365.0, 0.2, 0.05
    call_px = black_scholes_price(spot, strike, t, true_rate, vol, "call")
    put_px = black_scholes_price(spot, strike, t, true_rate, vol, "put")
    call_iv = implied_volatility(call_px, spot, strike, t, "call", rate=0.0)
    put_iv = implied_volatility(put_px, spot, strike, t, "put", rate=0.0)
    assert call_iv is not None and call_iv > vol
    assert put_iv is not None and put_iv < vol


def test_rate_on_or_before_ignores_future_prints():
    as_of = date(2024, 6, 14)
    rates = {
        as_of - timedelta(days=1): 0.04,
        as_of: 0.05,
        as_of + timedelta(days=3): 0.09,
        datetime(2024, 6, 20, 15, 0): 0.12,
    }
    assert rate_on_or_before(rates, as_of) == 0.05
    assert rate_on_or_before(rates, as_of - timedelta(days=1)) == 0.04
    # Weekend between the 14th and the 17th still uses the 14th, not the 17th.
    assert rate_on_or_before(rates, date(2024, 6, 16)) == 0.05
    assert rate_on_or_before(rates, date(2024, 6, 10), default=0.0) == 0.0
    assert rate_on_or_before({}, as_of, default=0.01) == 0.01
