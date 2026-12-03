"""Unit fixtures exercise math only — production loader still refuses empty IV."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from modules.options_sleeve_backtest import (
    approximate_structure_value,
    load_iv_history,
    point_in_time_ivr,
    resolve_iv_on_or_before,
    resolve_regime_gate,
    run_options_sleeve_backtest,
    simulate_credit_trade,
    summarize_sleeve_runs,
    trailing_return_composites,
)


def _unit_iv_history(n: int = 160) -> pd.DataFrame:
    # Deterministic fixture for unit tests (not production IV).
    dates = pd.bdate_range("2025-01-02", periods=n)
    rows = []
    for t in ["SPY", "QQQ", "XLK"]:
        for i, d in enumerate(dates):
            # Mildly varying IV so IVR is defined
            iv = 0.15 + 0.05 * abs(np.sin(i / 7.0))
            if t == "XLK":
                iv += 0.03
            rows.append(
                {
                    "as_of_date": d,
                    "ticker": t,
                    "atm_iv": iv,
                    "spot": 100.0 + i * 0.1,
                }
            )
    return pd.DataFrame(rows)


def _unit_prices(n: int = 120) -> pd.DataFrame:
    dates = pd.bdate_range("2024-11-01", periods=n)
    idx = np.arange(n)
    return pd.DataFrame(
        {
            "SPY": 400 + idx * 0.2 + 2 * np.sin(idx / 9.0),
            "QQQ": 350 + idx * 0.25 + 3 * np.sin(idx / 8.0),
            "XLK": 180 + idx * 0.15 + 4 * np.sin(idx / 6.0),
            "IWM": 180 + idx * 0.05,
            "XLF": 40 + idx * 0.02,
            "XLE": 80 + idx * 0.03,
            "XLV": 120 + idx * 0.04,
            "XLI": 110 + idx * 0.03,
            "XLY": 160 + idx * 0.05,
            "XLP": 70 + idx * 0.01,
            "XLU": 65 + idx * 0.01,
            "XLB": 85 + idx * 0.02,
            "XLRE": 40 + idx * 0.01,
            "XLC": 75 + idx * 0.02,
        },
        index=dates,
    )


def _write_iv_csv(path: Path, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def test_load_iv_history_merges_explicit_paths(tmp_path: Path):
    core = tmp_path / "atm_iv_databento_core3.csv"
    xlk = tmp_path / "atm_iv_databento_xlk.csv"
    xlf = tmp_path / "atm_iv_databento_xlf.csv"
    _write_iv_csv(
        core,
        [
            {
                "ticker": "SPY",
                "as_of_date": "2025-01-02",
                "atm_iv": 0.2,
                "source": "databento_cbbo",
            },
            {
                "ticker": "QQQ",
                "as_of_date": "2025-01-02",
                "atm_iv": 0.21,
                "source": "databento_cbbo",
            },
        ],
    )
    _write_iv_csv(
        xlk,
        [
            {
                "ticker": "XLK",
                "as_of_date": "2025-01-02",
                "atm_iv": 0.25,
                "source": "databento_cbbo",
            },
        ],
    )
    _write_iv_csv(
        xlf,
        [
            {
                "ticker": "XLF",
                "as_of_date": "2025-01-02",
                "atm_iv": 0.18,
                "source": "databento_cbbo",
            },
        ],
    )
    hist = load_iv_history([core, xlk, xlf])
    assert set(hist["ticker"]) == {"SPY", "QQQ", "XLK", "XLF"}
    assert hist["iv_pricing"].eq("r0q0").all()


def test_load_iv_history_source_priority_on_duplicate_date(tmp_path: Path):
    databento = tmp_path / "atm_iv_databento_spy.csv"
    bootstrap = tmp_path / "atm_iv_bootstrap.csv"
    _write_iv_csv(
        databento,
        [
            {
                "ticker": "SPY",
                "as_of_date": "2025-03-01",
                "atm_iv": 0.22,
                "source": "databento_cbbo",
            },
        ],
    )
    _write_iv_csv(
        bootstrap,
        [
            {
                "ticker": "SPY",
                "as_of_date": "2025-03-01",
                "atm_iv": 0.99,
                "source": "thetadata_eod",
            },
        ],
    )
    hist = load_iv_history([bootstrap, databento])
    row = hist.loc[hist["ticker"] == "SPY"].iloc[0]
    assert row["atm_iv"] == pytest.approx(0.22)
    assert row["source"] == "databento_cbbo"


def test_load_iv_history_refuses_mixed_pricing(tmp_path: Path):
    a = tmp_path / "atm_iv_databento_spy_a.csv"
    b = tmp_path / "atm_iv_databento_spy_b.csv"
    base = {
        "ticker": "SPY",
        "as_of_date": "2025-01-02",
        "atm_iv": 0.2,
        "source": "databento_cbbo",
    }
    _write_iv_csv(a, [{**base, "iv_pricing": "r0q0"}])
    _write_iv_csv(
        b,
        [
            {
                **base,
                "as_of_date": "2025-01-03",
                "iv_pricing": "r1q1",
            }
        ],
    )
    with pytest.raises(ValueError, match="mixes iv_pricing"):
        load_iv_history([a, b])


def test_load_iv_history_from_supabase_skips_local(tmp_path: Path, monkeypatch):
    local = tmp_path / "atm_iv_bootstrap.csv"
    _write_iv_csv(
        local,
        [
            {
                "ticker": "SPY",
                "as_of_date": "2025-01-02",
                "atm_iv": 0.5,
                "source": "thetadata_eod",
            },
        ],
    )

    def _fake_fetch() -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "ticker": "QQQ",
                    "as_of_date": "2025-02-01",
                    "atm_iv": 0.17,
                    "source": "databento_cbbo",
                },
            ]
        )

    monkeypatch.setattr(
        "modules.options_sleeve_backtest._fetch_iv_from_supabase",
        _fake_fetch,
    )
    hist = load_iv_history([local], from_supabase=True)
    assert list(hist["ticker"]) == ["QQQ"]
    assert hist["atm_iv"].iloc[0] == pytest.approx(0.17)


def test_load_iv_history_stable_ordering(tmp_path: Path):
    p = tmp_path / "atm_iv_databento_core3.csv"
    _write_iv_csv(
        p,
        [
            {
                "ticker": "QQQ",
                "as_of_date": "2025-01-03",
                "atm_iv": 0.2,
                "source": "databento_cbbo",
            },
            {
                "ticker": "SPY",
                "as_of_date": "2025-01-02",
                "atm_iv": 0.19,
                "source": "databento_cbbo",
            },
            {
                "ticker": "SPY",
                "as_of_date": "2025-01-04",
                "atm_iv": 0.18,
                "source": "thetadata_eod",
            },
        ],
    )
    first = load_iv_history([p])
    second = load_iv_history([p])
    pd.testing.assert_frame_equal(
        first.reset_index(drop=True),
        second.reset_index(drop=True),
    )


def test_point_in_time_ivr_uses_only_prior_rows():
    hist = _unit_iv_history()
    as_of = hist.loc[hist["ticker"] == "SPY", "as_of_date"].iloc[130]
    ivr = point_in_time_ivr(hist, "SPY", as_of)
    assert ivr is not None
    assert 0.0 <= ivr <= 100.0
    # Truncating future rows must not change IVR
    truncated = hist[hist["as_of_date"] <= as_of]
    assert abs(point_in_time_ivr(truncated, "SPY", as_of) - ivr) < 1e-12


def test_trailing_composites_omit_missing_names():
    px = _unit_prices()
    as_of = px.index[80]
    comps = trailing_return_composites(px, as_of, universe=["SPY", "QQQ", "XLK"])
    assert set(comps) == {"SPY", "QQQ", "XLK"}
    assert all(np.isfinite(v) for v in comps.values())


def test_approximate_credit_positive_for_put_spread():
    credit = approximate_structure_value(
        "bull_put_spread",
        spot=100.0,
        iv=0.2,
        width=2.0,
        short_delta=0.25,
        dte=37,
    )
    assert credit is not None and credit > 0


def test_simulate_trade_respects_take_profit_or_expiry():
    hist = _unit_iv_history()
    px = _unit_prices()["SPY"]
    entry = pd.Timestamp("2025-02-03")
    # ensure entry in path
    assert entry in px.index or px.loc[:entry].shape[0] > 0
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
    assert res.qty >= 1
    assert res.exit_reason in {"take_profit", "stop", "expiry"}


def test_put_spread_credit_uses_rate_and_dividend():
    base = approximate_structure_value(
        "bull_put_spread",
        spot=100.0,
        iv=0.2,
        width=2.0,
        short_delta=0.25,
        dte=37,
        rate=0.0,
        dividend_yield=0.0,
    )
    rich = approximate_structure_value(
        "bull_put_spread",
        spot=100.0,
        iv=0.2,
        width=2.0,
        short_delta=0.25,
        dte=37,
        rate=0.045,
        dividend_yield=0.015,
    )
    assert base is not None and rich is not None
    assert rich != pytest.approx(base)


def test_stale_iv_gap_skips_entry(monkeypatch):
    import config

    monkeypatch.setattr(config, "OPTIONS_BACKTEST_MAX_IV_STALE_DAYS", 5)
    hist = _unit_iv_history(n=40)
    spy = hist[hist["ticker"] == "SPY"].copy()
    # Drop 10 trading sessions before the entry month-end so IV is stale.
    spy = spy.iloc[:-10]
    hist = pd.concat([hist[hist["ticker"] != "SPY"], spy], ignore_index=True)
    px = _unit_prices()
    entry = pd.Timestamp("2025-04-30")
    assert entry in px.index or not px.loc[:entry].empty
    hit = resolve_iv_on_or_before(hist, "SPY", entry)
    assert hit.miss_reason == "stale"
    run = run_options_sleeve_backtest(
        hist,
        px,
        start="2025-04-01",
        end="2025-04-30",
        mode="naive_short_put",
        universe=["SPY"],
    )
    assert run.trades.empty
    assert run.skips_by_reason.get("stale_iv", 0) >= 1


def test_point_in_time_ivr_needs_min_observations():
    dates = pd.bdate_range("2025-01-02", periods=50)
    hist = pd.DataFrame(
        {
            "as_of_date": list(dates) * 2,
            "ticker": ["SPY"] * 50 + ["QQQ"] * 50,
            "atm_iv": [0.2] * 100,
            "spot": [100.0] * 100,
        }
    )
    as_of = dates[-1]
    assert point_in_time_ivr(hist, "SPY", as_of) is None
    assert point_in_time_ivr(hist, "QQQ", as_of) is None


def test_resolve_regime_gate_modes():
    import config

    gate, enforce, floor = resolve_regime_gate("strict")
    assert gate == "strict"
    assert enforce is True
    assert floor == float(config.OPTIONS_BACKTEST_REQUIRE_IVR_ABOVE)

    _, enforce_prod, prod_floor = resolve_regime_gate("production")
    assert enforce_prod is True
    assert prod_floor == float(config.OPTIONS_IVR_MIN)

    _, enforce_off, _ = resolve_regime_gate("off")
    assert enforce_off is False


def test_ivr_gate_records_skips_under_strict(monkeypatch):
    monkeypatch.setattr(
        "modules.options_sleeve_backtest.point_in_time_ivr",
        lambda *args, **kwargs: 25.0,
    )
    hist = _unit_iv_history()
    px = _unit_prices()
    run = run_options_sleeve_backtest(
        hist,
        px,
        start="2025-02-01",
        end="2025-04-30",
        mode="naive_short_put",
        universe=["SPY"],
        regime_gate="strict",
    )
    assert run.trades.empty
    assert run.skips_by_reason.get("ivr_gate", 0) >= 1


def test_regime_gate_off_allows_trades_blocked_by_strict(monkeypatch):
    monkeypatch.setattr(
        "modules.options_sleeve_backtest.point_in_time_ivr",
        lambda *args, **kwargs: 25.0,
    )
    hist = _unit_iv_history()
    px = _unit_prices()
    common = dict(
        iv_history=hist,
        prices=px,
        start="2025-02-01",
        end="2025-02-28",
        mode="naive_short_put",
        universe=["SPY"],
    )
    strict = run_options_sleeve_backtest(**common, regime_gate="strict")
    off = run_options_sleeve_backtest(**common, regime_gate="off")
    assert strict.trades.empty
    assert strict.skips_by_reason.get("ivr_gate", 0) >= 1
    assert len(off.trades) > 0


def test_always_skip_has_zero_trades_phase1_can_trade():
    hist = _unit_iv_history()
    px = _unit_prices()
    start, end = "2025-02-01", "2025-04-30"
    skip = run_options_sleeve_backtest(
        hist, px, start=start, end=end, mode="always_skip", universe=["SPY", "QQQ", "XLK"]
    )
    phase = run_options_sleeve_backtest(
        hist, px, start=start, end=end, mode="phase1", universe=["SPY", "QQQ", "XLK"]
    )
    naive = run_options_sleeve_backtest(
        hist, px, start=start, end=end, mode="naive_short_put", universe=["SPY", "QQQ", "XLK"]
    )
    assert skip.trades.empty
    assert len(naive.trades) >= len(phase.trades)
    summary = summarize_sleeve_runs(
        {
            "phase1_rules": phase.trades,
            "always_skip": skip.trades,
            "naive_short_put": naive.trades,
        },
        capital_usd=25_000.0,
        spy_prices=px["SPY"],
        start=pd.Timestamp(start),
        end=pd.Timestamp(end),
    )
    assert "always_skip" in set(summary["strategy"])
    assert "risk_matched_spy_hold" in set(summary["strategy"])
    zero = summary.loc[summary["strategy"] == "always_skip", "total_pnl_usd"].iloc[0]
    assert abs(zero) < 1e-12
