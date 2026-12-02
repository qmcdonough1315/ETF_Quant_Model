"""ATM IV rate and dividend options. No network — FRED is a fake http_get."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from modules.black_scholes_iv import black_scholes_price
from modules.dividend_yield import trailing_dividend_yield
from modules.thetadata_iv_bootstrap import (
    IV_PRICING_DTB3_TTM,
    IV_PRICING_R0Q0,
    R0_WARNING,
    AtmIvRow,
    ThetaIvBootstrapper,
    fetch_dtb3_rate_by_date,
    load_iv_pricing_inputs,
    pick_atm_iv_for_day,
    rows_to_frame,
    run_bootstrap,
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


def test_pick_atm_records_rate_on_or_before_and_pricing_label():
    as_of = date(2024, 6, 14)
    vol = 0.2
    chain = _priced_chain(as_of, rate=0.04, vol=vol)
    rates = {
        as_of - timedelta(days=3): 0.04,
        as_of + timedelta(days=1): 0.09,
    }
    row = pick_atm_iv_for_day(chain, 100.0, as_of, rate_by_date=rates, dividend_yield=0.0)
    plain = pick_atm_iv_for_day(chain, 100.0, as_of)
    assert row is not None and plain is not None
    assert row.rate == pytest.approx(0.04)
    assert row.dividend_yield == 0.0
    assert row.iv_pricing == IV_PRICING_DTB3_TTM
    assert abs(row.atm_iv - vol) < 1e-4
    assert plain.rate == 0.0
    assert plain.iv_pricing == IV_PRICING_R0Q0
    assert plain.atm_iv != row.atm_iv


def test_rows_to_frame_keeps_rate_dividend_and_pricing_label():
    row = AtmIvRow(
        as_of_date=date(2024, 6, 14),
        ticker="SPY",
        atm_iv=0.2,
        dte=30,
        call_iv=0.2,
        put_iv=0.2,
        spot=100.0,
        call_strike=100.0,
        put_strike=100.0,
        call_mid=1.0,
        put_mid=1.0,
        rate=0.045,
        dividend_yield=0.012,
        iv_pricing=IV_PRICING_DTB3_TTM,
    )
    frame = rows_to_frame([row])
    assert list(frame.columns[-3:]) == ["rate", "dividend_yield", "iv_pricing"]
    assert frame.loc[0, "rate"] == pytest.approx(0.045)
    assert frame.loc[0, "dividend_yield"] == pytest.approx(0.012)
    assert frame.loc[0, "iv_pricing"] == IV_PRICING_DTB3_TTM
    zero = rows_to_frame(
        [
            AtmIvRow(
                as_of_date=date(2024, 6, 14),
                ticker="QQQ",
                atm_iv=0.2,
                dte=30,
                call_iv=None,
                put_iv=0.2,
                spot=100.0,
                call_strike=None,
                put_strike=100.0,
                call_mid=None,
                put_mid=1.0,
            )
        ]
    )
    assert zero.loc[0, "iv_pricing"] == IV_PRICING_R0Q0
    assert zero.loc[0, "rate"] == 0.0
    assert zero.loc[0, "dividend_yield"] == 0.0


def test_load_iv_pricing_without_fred_matches_zero_rate_and_dividend(monkeypatch, capsys):
    monkeypatch.delenv("FRED_API_KEY", raising=False)

    def boom(*_args, **_kwargs):
        raise AssertionError("network")

    monkeypatch.setattr(
        "modules.thetadata_iv_bootstrap.fetch_dtb3_rate_by_date", boom
    )
    monkeypatch.setattr("modules.dividend_yield.trailing_dividend_yield", boom)
    rates, dividend_for = load_iv_pricing_inputs(date(2024, 6, 3), date(2024, 6, 14))
    assert rates is None and dividend_for is None
    assert R0_WARNING in capsys.readouterr().out

    as_of = date(2024, 6, 14)
    chain = _priced_chain(as_of, rate=0.0, vol=0.22)
    via_defaults = pick_atm_iv_for_day(chain, 100.0, as_of)
    via_explicit = pick_atm_iv_for_day(
        chain, 100.0, as_of, rate=0.0, dividend_yield=0.0, rate_by_date=None
    )
    assert via_defaults is not None and via_explicit is not None
    assert via_defaults.atm_iv == via_explicit.atm_iv
    assert via_defaults.call_iv == via_explicit.call_iv
    assert via_defaults.put_iv == via_explicit.put_iv
    assert via_defaults.iv_pricing == IV_PRICING_R0Q0


def test_load_iv_pricing_pads_ten_days_and_returns_dividend_helper(monkeypatch):
    monkeypatch.setenv("FRED_API_KEY", "test-key")
    seen = {}

    def fake(start, end, **_kwargs):
        seen["start"] = start
        seen["end"] = end
        return {date(2024, 5, 31): 0.05}

    monkeypatch.setattr(
        "modules.thetadata_iv_bootstrap.fetch_dtb3_rate_by_date", fake
    )
    rates, dividend_for = load_iv_pricing_inputs(date(2024, 6, 10), date(2024, 6, 20))
    assert seen["start"] == date(2024, 5, 31)
    assert seen["end"] == date(2024, 6, 20)
    assert rates[date(2024, 5, 31)] == pytest.approx(0.05)
    assert dividend_for is trailing_dividend_yield


def _boot_without_client(**attrs) -> ThetaIvBootstrapper:
    boot = ThetaIvBootstrapper.__new__(ThetaIvBootstrapper)
    boot.rate = attrs.get("rate", 0.0)
    boot.dividend_yield = attrs.get("dividend_yield", 0.0)
    boot.rate_by_date = attrs.get("rate_by_date")
    boot.dividend_yield_for = attrs.get("dividend_yield_for")
    return boot


def test_bootstrap_symbol_without_fred_matches_explicit_zero_iv():
    as_of = date(2024, 6, 14)
    vol = 0.22
    chain = _priced_chain(as_of, rate=0.0, vol=vol)
    chain = chain.copy()
    chain["created"] = as_of
    spots = pd.DataFrame({"as_of_date": [as_of], "close": [100.0]})
    boot = _boot_without_client()
    boot.stock_eod = lambda *_a, **_k: spots
    boot.option_eod_chunk = lambda *_a, **_k: chain
    rows = boot.bootstrap_symbol("spy", as_of, as_of)
    explicit = pick_atm_iv_for_day(
        chain, 100.0, as_of, rate=0.0, dividend_yield=0.0, rate_by_date=None
    )
    assert len(rows) == 1
    assert rows[0].ticker == "SPY"
    assert explicit is not None
    assert rows[0].atm_iv == explicit.atm_iv
    assert rows[0].call_iv == explicit.call_iv
    assert rows[0].put_iv == explicit.put_iv
    assert rows[0].rate == 0.0
    assert rows[0].dividend_yield == 0.0
    assert rows[0].iv_pricing == IV_PRICING_R0Q0
    assert abs(rows[0].atm_iv - vol) < 1e-4


def test_bootstrap_symbol_uses_rate_on_or_before_and_that_days_dividend():
    as_of = date(2024, 6, 14)
    vol, rate, q = 0.2, 0.05, 0.015
    chain = _priced_chain(as_of, rate=rate, vol=vol, dividend_yield=q)
    chain = chain.copy()
    chain["created"] = as_of
    spots = pd.DataFrame({"as_of_date": [as_of], "close": [100.0]})
    seen: list[tuple[str, date]] = []

    def dividend_for(ticker: str, day: date) -> float:
        seen.append((ticker, day))
        assert day <= as_of
        return q

    boot = _boot_without_client(
        rate_by_date={
            as_of - timedelta(days=2): rate,
            as_of + timedelta(days=1): 0.09,
        },
        dividend_yield_for=dividend_for,
    )
    boot.stock_eod = lambda *_a, **_k: spots
    boot.option_eod_chunk = lambda *_a, **_k: chain
    rows = boot.bootstrap_symbol("SPY", as_of, as_of)
    assert seen == [("SPY", as_of)]
    assert len(rows) == 1
    assert rows[0].rate == pytest.approx(rate)
    assert rows[0].dividend_yield == pytest.approx(q)
    assert rows[0].iv_pricing == IV_PRICING_DTB3_TTM
    assert abs(rows[0].call_iv - vol) < 1e-4
    assert abs(rows[0].put_iv - vol) < 1e-4
    future = pick_atm_iv_for_day(chain, 100.0, as_of, rate=0.09, dividend_yield=q)
    assert future is not None
    assert rows[0].call_iv != future.call_iv


def test_run_bootstrap_without_fred_keeps_r0_q0(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.setenv("THETADATA_API_KEY", "theta-test")
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_KEY", raising=False)
    captured: list[dict] = []

    class FakeBoot:
        def __init__(self, **kwargs):
            captured.append(kwargs)

        def bootstrap_symbol(self, *_args, **_kwargs):
            return []

    monkeypatch.setattr(
        "modules.thetadata_iv_bootstrap.ThetaIvBootstrapper", FakeBoot
    )

    def boom(*_args, **_kwargs):
        raise AssertionError("network")

    monkeypatch.setattr(
        "modules.thetadata_iv_bootstrap.fetch_dtb3_rate_by_date", boom
    )
    run_bootstrap(
        ["SPY"],
        start=date(2024, 6, 10),
        end=date(2024, 6, 14),
        artifact_path=tmp_path / "atm_iv_refresh.csv",
        upsert=False,
    )
    assert captured == [{"api_key": "theta-test"}]
    assert R0_WARNING in capsys.readouterr().out


def test_run_bootstrap_passes_dtb3_and_trailing_dividend(monkeypatch, tmp_path):
    monkeypatch.setenv("FRED_API_KEY", "test-key")
    monkeypatch.setenv("THETADATA_API_KEY", "theta-test")
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_KEY", raising=False)
    rates = {date(2024, 6, 13): 0.04, date(2024, 6, 15): 0.09}
    seen = {}

    def fake_fetch(start, end, **_kwargs):
        seen["window"] = (start, end)
        return rates

    monkeypatch.setattr(
        "modules.thetadata_iv_bootstrap.fetch_dtb3_rate_by_date", fake_fetch
    )
    captured: list[dict] = []

    class FakeBoot:
        def __init__(self, **kwargs):
            captured.append(kwargs)

        def bootstrap_symbol(self, *_args, **_kwargs):
            return []

    monkeypatch.setattr(
        "modules.thetadata_iv_bootstrap.ThetaIvBootstrapper", FakeBoot
    )
    run_bootstrap(
        ["SPY"],
        start=date(2024, 6, 10),
        end=date(2024, 6, 14),
        artifact_path=tmp_path / "atm_iv_refresh.csv",
        upsert=False,
    )
    assert seen["window"] == (date(2024, 5, 31), date(2024, 6, 14))
    assert captured[0]["api_key"] == "theta-test"
    assert captured[0]["rate_by_date"] == rates
    assert captured[0]["dividend_yield_for"] is trailing_dividend_yield
    text = (tmp_path / "atm_iv_refresh.csv").read_text()
    assert "test-key" not in text


def test_databento_paths_forward_rate_and_dividend(monkeypatch, tmp_path, capsys):
    from modules.databento_iv_bootstrap import (
        _atm_row_for_day,
        cbbo_df_to_option_day,
        run_bootstrap as databento_run,
    )

    as_of = date(2024, 10, 16)
    vol, rate, q = 0.2, 0.04, 0.012
    spot = strike = 525.0
    t = 30 / 365.0
    call_px = black_scholes_price(
        spot, strike, t, rate, vol, "call", dividend_yield=q
    )
    put_px = black_scholes_price(
        spot, strike, t, rate, vol, "put", dividend_yield=q
    )
    cbbo = pd.DataFrame(
        {
            "symbol": ["SPY   241115C00525000", "SPY   241115P00525000"],
            "bid_px_00": [call_px, put_px],
            "ask_px_00": [call_px, put_px],
        }
    )
    monkeypatch.setattr(
        "modules.databento_iv_bootstrap.download_eod_cbbo_day",
        lambda *_a, **_k: cbbo,
    )
    rates = {as_of - timedelta(days=1): rate, as_of + timedelta(days=1): 0.09}
    seen: list[tuple[str, date]] = []

    def dividend_for(ticker: str, day: date) -> float:
        seen.append((ticker, day))
        return q

    row = _atm_row_for_day(
        "SPY",
        as_of,
        spot,
        rate_by_date=rates,
        dividend_yield=dividend_for,
    )
    assert seen == [("SPY", as_of)]
    assert row is not None
    assert row.rate == pytest.approx(rate)
    assert row.dividend_yield == pytest.approx(q)
    assert row.iv_pricing == IV_PRICING_DTB3_TTM
    assert row.source == "databento_cbbo"
    assert abs(row.call_iv - vol) < 1e-4
    assert abs(row.put_iv - vol) < 1e-4

    zero_px_call = black_scholes_price(spot, strike, t, 0.0, vol, "call")
    zero_px_put = black_scholes_price(spot, strike, t, 0.0, vol, "put")
    zero_cbbo = cbbo.copy()
    zero_cbbo["bid_px_00"] = [zero_px_call, zero_px_put]
    zero_cbbo["ask_px_00"] = [zero_px_call, zero_px_put]
    monkeypatch.setattr(
        "modules.databento_iv_bootstrap.download_eod_cbbo_day",
        lambda *_a, **_k: zero_cbbo,
    )
    zero_row = _atm_row_for_day("SPY", as_of, spot)
    explicit = pick_atm_iv_for_day(cbbo_df_to_option_day(zero_cbbo), spot, as_of)
    assert zero_row is not None and explicit is not None
    assert zero_row.call_iv == explicit.call_iv
    assert zero_row.put_iv == explicit.put_iv
    assert zero_row.atm_iv == explicit.atm_iv
    assert zero_row.iv_pricing == IV_PRICING_R0Q0
    assert zero_row.rate == 0.0
    assert zero_row.dividend_yield == 0.0

    monkeypatch.delenv("DATABENTO_API_KEY", raising=False)
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    forwarded: list[dict] = []

    def capture(name):
        def _inner(*_args, **kwargs):
            forwarded.append({"name": name, **kwargs})
            return [
                AtmIvRow(
                    as_of_date=date(2024, 6, 14),
                    ticker="SPY",
                    atm_iv=0.2,
                    dte=30,
                    call_iv=0.2,
                    put_iv=0.2,
                    spot=100.0,
                    call_strike=100.0,
                    put_strike=100.0,
                    call_mid=1.0,
                    put_mid=1.0,
                )
            ]

        return _inner

    monkeypatch.setattr(
        "modules.databento_iv_bootstrap.bootstrap_eod_backwards",
        capture("back"),
    )
    monkeypatch.setattr(
        "modules.databento_iv_bootstrap.bootstrap_symbol_eod",
        capture("fwd"),
    )
    databento_run(
        ["SPY"],
        start=date(2024, 6, 10),
        end=date(2024, 6, 14),
        budget_usd=10_000,
        artifact_path=tmp_path / "fwd.csv",
        upsert=False,
        backwards=False,
    )
    databento_run(
        ["SPY"],
        start=date(2024, 6, 10),
        end=date(2024, 6, 14),
        budget_usd=10_000,
        artifact_path=tmp_path / "back.csv",
        upsert=False,
        backwards=True,
    )
    assert {item["name"] for item in forwarded} == {"fwd", "back"}
    assert all(item["rate_by_date"] is None for item in forwarded)
    assert all(item["dividend_yield"] == 0.0 for item in forwarded)
    assert R0_WARNING in capsys.readouterr().out

    monkeypatch.setenv("FRED_API_KEY", "test-key")
    priced = {date(2024, 6, 7): 0.041}
    monkeypatch.setattr(
        "modules.thetadata_iv_bootstrap.fetch_dtb3_rate_by_date",
        lambda *_a, **_k: priced,
    )
    forwarded.clear()
    databento_run(
        ["QQQ"],
        start=date(2024, 6, 10),
        end=date(2024, 6, 14),
        budget_usd=10_000,
        artifact_path=tmp_path / "priced.csv",
        upsert=False,
        backwards=True,
    )
    assert forwarded[-1]["name"] == "back"
    assert forwarded[-1]["rate_by_date"] == priced
    assert forwarded[-1]["dividend_yield"] is trailing_dividend_yield


def test_sql_and_workflows_expose_pricing_columns():
    root = Path(__file__).resolve().parents[1]
    sql = (root / "supabase_option_iv_history.sql").read_text().lower()
    assert "add column if not exists rate" in sql
    assert "add column if not exists dividend_yield" in sql
    assert "add column if not exists iv_pricing" in sql
    assert "unique (as_of_date, ticker, source)" in sql
    assert "drop constraint" not in sql
    for name in ("iv_refresh.yml", "weekly_run.yml"):
        text = (root / ".github" / "workflows" / name).read_text()
        assert "FRED_API_KEY: ${{ secrets.FRED_API_KEY }}" in text


def test_option_iv_rank_latest_view_one_row_per_ticker():
    root = Path(__file__).resolve().parents[1]
    sql = (root / "supabase_option_iv_history.sql").read_text().lower()
    assert "option_iv_rank_latest_v2" not in sql
    view_start = sql.index("create or replace view public.option_iv_rank_latest")
    view_block = sql[view_start : view_start + 2500]
    assert "partition by ticker" in view_block
    assert "partition by ticker, source" not in view_block
    assert "databento_cbbo" in view_block
    assert "thetadata_eod" in view_block
    assert "coalesce(h.iv_pricing, 'r0q0')" in view_block
    assert " iv_pricing," in view_block
