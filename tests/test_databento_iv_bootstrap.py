"""Unit tests for Databento IV bootstrap helpers (no network)."""

from __future__ import annotations

from datetime import date
from unittest.mock import patch

import pandas as pd

from modules.databento_iv_bootstrap import (
    bootstrap_eod_backwards,
    cbbo_df_to_option_day,
    estimate_cost_report,
    heuristic_eod_cbbo_cost,
    heuristic_full_session_cbbo_cost,
    latest_weekday,
    parse_occ_symbol,
    render_cost_markdown,
    trading_days,
)


def test_parse_occ_symbol():
    p = parse_occ_symbol("SPY   241115P00525000")
    assert p is not None
    assert p["root"] == "SPY"
    assert p["expiration"] == date(2024, 11, 15)
    assert p["right"] == "put"
    assert abs(p["strike"] - 525.0) < 1e-9


def test_spot_from_yfinance_uses_unadjusted_close():
    """Option spots must use raw Close (auto_adjust=False), not Adj Close."""
    from modules.databento_iv_bootstrap import spot_from_yfinance

    idx = pd.to_datetime(["2024-01-02", "2024-01-03"])
    frame = pd.DataFrame(
        {
            "Open": [100.0, 101.0],
            "High": [101.0, 102.0],
            "Low": [99.0, 100.0],
            "Close": [100.5, 101.5],
            "Adj Close": [80.0, 81.0],
            "Volume": [1_000_000, 1_100_000],
        },
        index=idx,
    )
    captured: dict = {}

    def fake_download(*_args, **kwargs):
        captured.update(kwargs)
        return frame

    with patch("yfinance.download", side_effect=fake_download):
        out = spot_from_yfinance("SPY", date(2024, 1, 2), date(2024, 1, 3))

    assert captured.get("auto_adjust") is False
    assert out[date(2024, 1, 2)] == 100.5
    assert out[date(2024, 1, 3)] == 101.5
    assert 80.0 not in out.values()
    assert 81.0 not in out.values()


def test_latest_weekday_skips_weekend():
    assert latest_weekday(date(2026, 11, 22)) == date(2026, 11, 20)  # Sun → Fri
    assert latest_weekday(date(2026, 11, 20)) == date(2026, 11, 20)


def test_cbbo_df_to_option_day_last_snapshot():
    df = pd.DataFrame(
        {
            "symbol": [
                "SPY   241115C00525000",
                "SPY   241115C00525000",
                "SPY   241115P00525000",
            ],
            "bid_px_00": [1.0, 1.2, 2.0],
            "ask_px_00": [1.1, 1.3, 2.2],
        }
    )
    out = cbbo_df_to_option_day(df)
    assert len(out) == 2
    call = out[out["right"] == "call"].iloc[0]
    assert abs(float(call["bid"]) - 1.2) < 1e-12  # last snapshot kept


def test_cost_heuristics_eod_cheaper_than_full_session():
    tickers = ["SPY", "QQQ"]
    start, end = date(2024, 1, 1), date(2024, 1, 31)
    eod = heuristic_eod_cbbo_cost(tickers, start, end)
    full = heuristic_full_session_cbbo_cost(tickers, start, end)
    assert eod > 0
    assert full > eod * 10


def test_estimate_report_markdown_without_api_key(monkeypatch):
    monkeypatch.delenv("DATABENTO_API_KEY", raising=False)
    report = estimate_cost_report(
        ["SPY", "QQQ"],
        start=date(2019, 11, 10),
        end=date(2025, 11, 10),
        budget_usd=125.0,
    )
    md = render_cost_markdown(report)
    assert "cbbo-1m" in md
    assert "$125" in md or "125" in md
    eod = next(x for x in report["lines"] if x["mode"] == "eod_window")
    full = next(x for x in report["lines"] if x["mode"] == "full_session")
    assert eod["cost_usd"] < full["cost_usd"]
    assert report["budget_packs"]
    assert any(p["name"] == "core3_full_history" for p in report["budget_packs"])
    assert "Budget packs" in md
    assert report["calibration"]["method"] == "heuristic"


def test_phase1_full_history_needs_budget_pack(monkeypatch):
    monkeypatch.delenv("DATABENTO_API_KEY", raising=False)
    from modules.options_sleeve import PHASE1_OPTIONABLE_ETFS

    report = estimate_cost_report(
        PHASE1_OPTIONABLE_ETFS,
        start=date(2019, 11, 10),
        end=date(2025, 11, 10),
        budget_usd=125.0,
    )
    eod = next(x for x in report["lines"] if x["mode"] == "eod_window")
    assert eod["fits_budget"] is False
    packs = {p["name"]: p for p in report["budget_packs"]}
    assert packs["core3_full_history"]["fits_budget"] is True
    assert packs["phase1_prefix_full_history"]["fits_budget"] is True
    assert len(packs["phase1_prefix_full_history"]["tickers"]) < len(PHASE1_OPTIONABLE_ETFS)
    assert "all_tickers_recent_window" in packs
    assert packs["all_tickers_recent_window"]["fits_budget"] is True


def test_backwards_is_day_major_and_stops_on_budget():
    """Newest day first; all tickers before older day; stop when day won't fit."""
    start, end = date(2024, 1, 2), date(2024, 1, 5)  # Tue–Fri
    tickers = ["SPY", "QQQ"]
    spots = {
        "SPY": {d: 100.0 for d in trading_days(start, end)},
        "QQQ": {d: 200.0 for d in trading_days(start, end)},
    }
    pulled: list[tuple[str, date]] = []

    def fake_cost(*, schema, symbols, start, end, stype_in="parent", api_key=None):
        # $0.40 per ticker EOD window — one full day (2 tickers) fits $1, second does not.
        return 0.4

    def fake_atm(ticker, day, spot, api_key=None):
        from modules.thetadata_iv_bootstrap import AtmIvRow

        pulled.append((ticker, day))
        return AtmIvRow(
            as_of_date=day,
            ticker=ticker,
            atm_iv=0.2,
            dte=30,
            call_iv=0.2,
            put_iv=0.2,
            spot=spot,
            call_strike=spot,
            put_strike=spot,
            call_mid=1.0,
            put_mid=1.0,
            source="test",
        )

    budget = [1.0]  # one full aligned day only
    with patch(
        "modules.databento_iv_bootstrap.spot_from_yfinance",
        side_effect=lambda t, *a, **k: spots[t],
    ), patch(
        "modules.databento_iv_bootstrap.get_cost_usd", side_effect=fake_cost
    ), patch(
        "modules.databento_iv_bootstrap._atm_row_for_day", side_effect=fake_atm
    ):
        rows = bootstrap_eod_backwards(
            tickers, start, end, budget_remaining=budget, pause_every=0
        )

    assert pulled == [("SPY", date(2024, 1, 5)), ("QQQ", date(2024, 1, 5))]
    assert len(rows) == 2
    assert abs(budget[0] - 0.2) < 1e-9
