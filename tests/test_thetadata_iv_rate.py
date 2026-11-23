"""ATM IV rate and dividend options. No network — FRED is a fake http_get."""

from __future__ import annotations

import json
from datetime import date, timedelta

import pandas as pd
import pytest

from modules.black_scholes_iv import black_scholes_price
from modules.thetadata_iv_bootstrap import (
    fetch_dtb3_rate_by_date,
    pick_atm_iv_for_day,
)


def _chain(as_of: date, call_px: float, put_px: float, *, strike: float = 100.0, dte: int = 30):
    expiration = as_of + timedelta(days=dte)
    return pd.DataFrame(
        [
            {
                "expiration": expiration,
                "right": "call",
                "strike": strike,
                "bid": call_px,
                "ask": call_px,
                "close": call_px,
            },
            {
                "expiration": expiration,
                "right": "put",
                "strike": strike,
                "bid": put_px,
                "ask": put_px,
                "close": put_px,
            },
        ]
    )


def _priced_chain(as_of: date, *, rate: float, vol: float, dividend_yield: float = 0.0):
    spot, strike, t = 100.0, 100.0, 30 / 365.0
    call_px = black_scholes_price(
        spot, strike, t, rate, vol, "call", dividend_yield=dividend_yield
    )
    put_px = black_scholes_price(
        spot, strike, t, rate, vol, "put", dividend_yield=dividend_yield
    )
    return _chain(as_of, call_px, put_px, strike=strike)


def test_pick_atm_default_matches_explicit_zero_rate_and_dividend():
    as_of = date(2024, 6, 14)
    vol = 0.22
    chain = _priced_chain(as_of, rate=0.0, vol=vol)
    omitted = pick_atm_iv_for_day(chain, 100.0, as_of)
    explicit = pick_atm_iv_for_day(
        chain, 100.0, as_of, rate=0.0, dividend_yield=0.0, rate_by_date=None
    )
    assert omitted is not None and explicit is not None
    assert omitted.call_iv == explicit.call_iv
    assert omitted.put_iv == explicit.put_iv
    assert omitted.atm_iv == explicit.atm_iv
    assert abs(omitted.call_iv - vol) < 1e-4
    assert abs(omitted.put_iv - vol) < 1e-4


def test_pick_atm_rate_by_date_uses_quote_date_not_a_later_print():
    as_of = date(2024, 6, 14)
    vol = 0.2
    chain = _priced_chain(as_of, rate=0.05, vol=vol)
    rates = {
        as_of - timedelta(days=1): 0.04,
        as_of: 0.05,
        as_of + timedelta(days=1): 0.09,
    }
    via_map = pick_atm_iv_for_day(chain, 100.0, as_of, rate_by_date=rates)
    via_asof = pick_atm_iv_for_day(chain, 100.0, as_of, rate=0.05)
    via_future = pick_atm_iv_for_day(chain, 100.0, as_of, rate=0.09)
    assert via_map is not None and via_asof is not None and via_future is not None
    assert via_map.call_iv == via_asof.call_iv
    assert via_map.put_iv == via_asof.put_iv
    assert via_map.call_iv != via_future.call_iv
    assert abs(via_map.atm_iv - vol) < 1e-4


def test_pick_atm_rate_by_date_falls_back_when_every_print_is_in_the_future():
    as_of = date(2024, 6, 14)
    chain = _priced_chain(as_of, rate=0.01, vol=0.2)
    future_only = {as_of + timedelta(days=2): 0.05}
    via_map = pick_atm_iv_for_day(
        chain, 100.0, as_of, rate=0.01, rate_by_date=future_only
    )
    explicit = pick_atm_iv_for_day(chain, 100.0, as_of, rate=0.01)
    wrong = pick_atm_iv_for_day(chain, 100.0, as_of, rate=0.05)
    assert via_map is not None and explicit is not None and wrong is not None
    assert via_map.call_iv == explicit.call_iv
    assert via_map.call_iv != wrong.call_iv


def test_pick_atm_dividend_yield_round_trips():
    as_of = date(2024, 6, 14)
    vol, q = 0.18, 0.015
    chain = _priced_chain(as_of, rate=0.0, vol=vol, dividend_yield=q)
    picked = pick_atm_iv_for_day(chain, 100.0, as_of, dividend_yield=q)
    ignored = pick_atm_iv_for_day(chain, 100.0, as_of)
    assert picked is not None and ignored is not None
    assert abs(picked.call_iv - vol) < 1e-4
    assert abs(picked.put_iv - vol) < 1e-4
    assert picked.call_iv != ignored.call_iv


def test_fetch_dtb3_parses_percent_and_does_not_keep_later_or_missing():
    captured: list[str] = []
    payload = {
        "observations": [
            {"date": "2024-06-13", "value": "5.25"},
            {"date": "2024-06-14", "value": "."},
            {"date": "2024-06-17", "value": "5.30"},
            {"date": "2024-06-18", "value": "9.99"},
        ]
    }

    def http_get(url: str) -> bytes:
        captured.append(url)
        return json.dumps(payload).encode()

    rates = fetch_dtb3_rate_by_date(
        date(2024, 6, 13),
        date(2024, 6, 17),
        api_key="test-key",
        http_get=http_get,
    )
    assert captured and "series_id=DTB3" in captured[0]
    assert "observation_start=2024-06-13" in captured[0]
    assert "observation_end=2024-06-17" in captured[0]
    assert rates[date(2024, 6, 13)] == pytest.approx(0.0525)
    assert date(2024, 6, 14) not in rates
    assert rates[date(2024, 6, 17)] == pytest.approx(0.053)
    assert date(2024, 6, 18) not in rates


def test_fetch_dtb3_missing_key_does_not_call_network(monkeypatch):
    monkeypatch.delenv("FRED_API_KEY", raising=False)

    def http_get(_url: str) -> bytes:
        raise AssertionError("network")

    with pytest.raises(RuntimeError, match="FRED_API_KEY"):
        fetch_dtb3_rate_by_date(
            date(2024, 1, 1),
            date(2024, 1, 31),
            api_key="",
            http_get=http_get,
        )


def test_fetch_dtb3_redacts_api_key_from_errors():
    secret = "super-secret-fred-key"

    def http_get(url: str) -> bytes:
        raise RuntimeError(f"GET {url} failed")

    with pytest.raises(RuntimeError) as exc:
        fetch_dtb3_rate_by_date(
            date(2024, 1, 2),
            date(2024, 1, 5),
            api_key=secret,
            http_get=http_get,
        )
    message = str(exc.value)
    assert secret not in message
    assert "REDACTED" in message
