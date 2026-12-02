"""Offline IV repricer. FRED and dividends are monkeypatched — no vendors."""

from __future__ import annotations

import importlib.util
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from modules.black_scholes_iv import black_scholes_price, implied_volatility


def _load():
    path = Path(__file__).resolve().parents[1] / "scripts" / "reprice_iv_artifact.py"
    spec = importlib.util.spec_from_file_location("reprice_iv_artifact_under_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _quote(as_of: date, ticker: str, *, rate: float, q: float, vol: float = 0.2):
    spot = strike = 100.0
    dte = 30
    t = dte / 365.0
    call_mid = black_scholes_price(
        spot, strike, t, rate, vol, "call", dividend_yield=q
    )
    put_mid = black_scholes_price(
        spot, strike, t, rate, vol, "put", dividend_yield=q
    )
    call_iv = implied_volatility(call_mid, spot, strike, t, "call", rate=0.0)
    put_iv = implied_volatility(put_mid, spot, strike, t, "put", rate=0.0)
    atm = 0.5 * (call_iv + put_iv)
    return {
        "as_of_date": as_of.isoformat(),
        "ticker": ticker,
        "atm_iv": atm,
        "dte": dte,
        "call_iv": call_iv,
        "put_iv": put_iv,
        "spot": spot,
        "call_strike": strike,
        "put_strike": strike,
        "call_mid": call_mid,
        "put_mid": put_mid,
        "source": "databento_cbbo",
        "_vol": vol,
        "_rate": rate,
        "_q": q,
    }


def _write(path: Path, rows: list[dict]) -> str:
    frame = pd.DataFrame(rows)
    keep = [c for c in frame.columns if not c.startswith("_")]
    frame[keep].to_csv(path, index=False)
    return path.read_text()


def test_reprice_reproduces_stored_ivs_at_zero_rate_and_dividend(tmp_path, capsys):
    mod = _load()
    as_of = date(2024, 6, 14)
    spy = _quote(as_of, "SPY", rate=0.0, q=0.0, vol=0.22)
    qqq = _quote(as_of, "QQQ", rate=0.0, q=0.0, vol=0.18)
    src = tmp_path / "atm_iv_databento_core3.csv"
    original = _write(src, [spy, qqq])

    def rates(start, end, **_kwargs):
        assert start == as_of - timedelta(days=10)
        assert end == as_of
        return {as_of - timedelta(days=1): 0.0}

    def dividend(_ticker, _as_of):
        return 0.0

    mod.fetch_dtb3_rate_by_date = rates
    mod.trailing_dividend_yield = dividend
    assert mod.reprice_files([src]) == 0
    dest = tmp_path / "atm_iv_databento_core3_repriced.csv"
    assert dest.is_file()
    assert src.read_text() == original
    out = pd.read_csv(dest)
    assert list(out["iv_pricing"]) == ["dtb3_ttm", "dtb3_ttm"]
    assert list(out["rate"]) == [0.0, 0.0]
    assert list(out["dividend_yield"]) == [0.0, 0.0]
    for row, src_row in zip(out.itertuples(index=False), (spy, qqq)):
        assert abs(row.atm_iv - src_row["atm_iv"]) < 1e-4
        assert abs(row.call_iv - src_row["call_iv"]) < 1e-4
        assert abs(row.put_iv - src_row["put_iv"]) < 1e-4
        assert abs(row.atm_iv - src_row["_vol"]) < 1e-4
        assert abs(row.atm_iv_r0q0 - src_row["atm_iv"]) < 1e-8
        assert row.source == "databento_cbbo"
    text = capsys.readouterr().out
    assert "SPY" in text and "QQQ" in text
    assert "mean atm_iv change" in text and "max atm_iv change" in text
    for ticker, group in out.groupby("ticker"):
        delta = group["atm_iv"] - group["atm_iv_r0q0"]
        assert f"{ticker}: mean atm_iv change={float(delta.mean()):+.6f}" in text
        assert f"max atm_iv change={float(delta.max()):+.6f}" in text


def test_reprice_uses_rate_on_or_before_and_does_not_touch_source(tmp_path):
    mod = _load()
    as_of = date(2024, 6, 14)
    rate, q, vol = 0.05, 0.015, 0.2
    row = _quote(as_of, "XLK", rate=rate, q=q, vol=vol)
    src = tmp_path / "atm_iv_databento_XLK.csv"
    original = _write(src, [row])
    future = as_of + timedelta(days=1)

    def rates(_start, _end, **_kwargs):
        return {as_of - timedelta(days=2): rate, future: 0.09}

    mod.fetch_dtb3_rate_by_date = rates
    mod.trailing_dividend_yield = lambda ticker, day: q if day == as_of else 0.0
    assert mod.reprice_files([src]) == 0
    assert src.read_text() == original
    out = pd.read_csv(tmp_path / "atm_iv_databento_XLK_repriced.csv")
    assert out.loc[0, "rate"] == pytest.approx(rate)
    assert out.loc[0, "rate"] != pytest.approx(0.09)
    assert out.loc[0, "dividend_yield"] == pytest.approx(q)
    assert abs(out.loc[0, "call_iv"] - vol) < 1e-4
    assert abs(out.loc[0, "put_iv"] - vol) < 1e-4
    assert abs(out.loc[0, "atm_iv"] - vol) < 1e-4
    assert abs(out.loc[0, "atm_iv_r0q0"] - row["atm_iv"]) < 1e-8


def test_reprice_fred_failure_writes_nothing(tmp_path):
    mod = _load()
    rows = [_quote(date(2024, 6, 14), "SPY", rate=0.0, q=0.0)]
    core = tmp_path / "atm_iv_databento_core3.csv"
    sector = tmp_path / "atm_iv_databento_XLF.csv"
    core_text = _write(core, rows)
    sector_text = _write(sector, rows)

    def boom(*_args, **_kwargs):
        raise RuntimeError("FRED_API_KEY is not set")

    mod.fetch_dtb3_rate_by_date = boom
    assert mod.reprice_files([core, sector]) == 1
    assert not (tmp_path / "atm_iv_databento_core3_repriced.csv").exists()
    assert not (tmp_path / "atm_iv_databento_XLF_repriced.csv").exists()
    assert core.read_text() == core_text
    assert sector.read_text() == sector_text

    mod.fetch_dtb3_rate_by_date = lambda *_a, **_k: {}
    assert mod.reprice_files([core]) == 1
    assert not (tmp_path / "atm_iv_databento_core3_repriced.csv").exists()


def test_discover_covers_core3_sector_and_theta_with_mids(tmp_path, capsys):
    mod = _load()
    good = [_quote(date(2024, 6, 14), "SPY", rate=0.0, q=0.0)]
    core = tmp_path / "atm_iv_databento_core3.csv"
    xlk = tmp_path / "atm_iv_databento_XLK.csv"
    _write(core, good)
    _write(xlk, good)
    (tmp_path / "atm_iv_databento_core3_repriced.csv").write_text("already\n")
    (tmp_path / "atm_iv_databento_core3.gaps.csv").write_text("ticker,day,reason\n")
    bare = tmp_path / "atm_iv_bootstrap.csv"
    bare.write_text("as_of_date,ticker,atm_iv\n2024-06-14,SPY,0.2\n")
    refresh = tmp_path / "atm_iv_refresh.csv"
    _write(refresh, good)

    found = [p.name for p in mod.discover_iv_csvs(tmp_path)]
    assert found == [
        "atm_iv_databento_XLK.csv",
        "atm_iv_databento_core3.csv",
        "atm_iv_bootstrap.csv",
        "atm_iv_refresh.csv",
    ]
    mod.fetch_dtb3_rate_by_date = lambda *_a, **_k: {date(2024, 6, 14): 0.0}
    mod.trailing_dividend_yield = lambda *_a, **_k: 0.0
    assert mod.reprice_files(mod.discover_iv_csvs(tmp_path)) == 0
    assert (tmp_path / "atm_iv_databento_core3_repriced.csv").read_text() != "already\n"
    assert (tmp_path / "atm_iv_databento_XLK_repriced.csv").is_file()
    assert (tmp_path / "atm_iv_refresh_repriced.csv").is_file()
    assert not (tmp_path / "atm_iv_bootstrap_repriced.csv").exists()
    assert "missing" in capsys.readouterr().out
    assert bare.read_text().startswith("as_of_date,ticker,atm_iv")


def test_reprice_mixed_frame_skips_dtb3_ttm_reprices_r0q0(tmp_path, capsys):
    mod = _load()
    as_of = date(2024, 6, 14)
    rate, q, vol = 0.05, 0.01, 0.25
    priced = _quote(as_of, "XLF", rate=rate, q=q, vol=vol)
    priced["iv_pricing"] = "dtb3_ttm"
    priced["rate"] = rate
    priced["dividend_yield"] = q
    unpriced = _quote(as_of, "XLK", rate=0.0, q=0.0, vol=0.2)
    unpriced["iv_pricing"] = "r0q0"
    src = tmp_path / "atm_iv_databento_mixed.csv"
    _write(src, [priced, unpriced])

    mod.fetch_dtb3_rate_by_date = lambda *_a, **_k: {as_of: rate}
    mod.trailing_dividend_yield = lambda *_a, **_k: q
    assert mod.reprice_files([src]) == 0
    out = pd.read_csv(tmp_path / "atm_iv_databento_mixed_repriced.csv")
    xlf = out.loc[out["ticker"] == "XLF"].iloc[0]
    xlk = out.loc[out["ticker"] == "XLK"].iloc[0]
    assert xlf["iv_pricing"] == "dtb3_ttm"
    assert abs(xlf["atm_iv"] - priced["atm_iv"]) < 1e-8
    assert abs(xlf["call_iv"] - priced["call_iv"]) < 1e-8
    assert abs(xlf["put_iv"] - priced["put_iv"]) < 1e-8
    assert abs(xlf["rate"] - rate) < 1e-8
    assert abs(xlf["dividend_yield"] - q) < 1e-8
    assert pd.isna(xlf["atm_iv_r0q0"])
    assert pd.isna(xlf["call_iv_r0q0"])
    assert pd.isna(xlf["put_iv_r0q0"])
    assert xlk["iv_pricing"] == "dtb3_ttm"
    assert abs(xlk["atm_iv"] - unpriced["_vol"]) < 2e-4
    assert abs(xlk["atm_iv_r0q0"] - unpriced["atm_iv"]) < 1e-8
    text = capsys.readouterr().out
    assert "repriced=1 already_priced=1" in text


def test_reprice_cli_has_no_upsert_flag():
    mod = _load()
    parser = mod.build_parser()
    dests = {action.dest for action in parser._actions}
    assert "upsert" not in dests
    text = Path(mod.__file__).read_text()
    assert "import supabase" not in text
    assert "upsert_supabase" not in text
    assert "ThetaClient" not in text
    assert "import databento" not in text
