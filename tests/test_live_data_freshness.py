"""Live-run freshness: decision month, partial bars, and stale-input halt.

Fetchers are mocked. These tests do not touch the network, Supabase, or Alpaca.
"""

from __future__ import annotations

import io
import zipfile
from datetime import date, datetime

import pandas as pd
import pytest

import config
from main import main
from modules.data_ingestion import fetch_etf_returns, fetch_ken_french_factors, fetch_macro_indicators
from modules.point_in_time import (
    data_staleness_records,
    ken_french_asof,
    ken_french_expected_latest_month,
    live_decision_asof,
    warn_stale_factors,
)

DECISION = pd.Period("2026-11", freq="M")

FF5_CSV = """header

,Mkt-RF,SMB,HML,RMW,CMA,RF
202608,    1.00,    0.10,    0.10,    0.10,    0.10,    0.30
202609,    2.00,    0.20,    0.20,    0.20,    0.20,    0.30
202610,   -1.00,   -0.10,   -0.10,   -0.10,   -0.10,    0.30

"""

MOM_CSV = """header

,Mom
202608,    0.50
202609,    0.60
202610,    0.70

"""


def _zip_csv(name: str, body: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(name, body)
    return buf.getvalue()


def _panel(end: str, columns: list[str], source: str | None) -> pd.DataFrame:
    idx = pd.period_range(end=end, periods=4, freq="M")
    frame = pd.DataFrame({col: [0.01] * len(idx) for col in columns}, index=idx)
    if source is not None:
        frame.attrs["source"] = source
        frame.attrs["latest_month"] = idx.max()
    return frame


def _macro_panel(
    monthly_end: str,
    *,
    daily_end: str | None = None,
    source: str = "live",
) -> pd.DataFrame:
    """Macro frame with monthly national accounts through `monthly_end` and market series through `daily_end`."""
    if daily_end is None:
        daily_end = monthly_end
    end = max(pd.Period(monthly_end, freq="M"), pd.Period(daily_end, freq="M"))
    idx = pd.period_range(end=end, periods=6, freq="M")
    frame = pd.DataFrame(index=idx)
    monthly_cap = pd.Period(monthly_end, freq="M")
    daily_cap = pd.Period(daily_end, freq="M")
    for series_id, column in config.MACRO_FRED_SERIES.items():
        # Any configured publication lag uses monthly_end (CPI/M2/INDPRO=2,
        # STLFSI4=1). Lag-0 market series use daily_end.
        cap = monthly_cap if config.MACRO_PUBLICATION_LAG_MONTHS.get(series_id, 0) else daily_cap
        frame[column] = [0.01 if period <= cap else float("nan") for period in idx]
    frame.attrs["source"] = source
    frame.attrs["latest_month"] = idx.max()
    return frame


def _yahoo_bars(months: list[str]) -> pd.DataFrame:
    idx = pd.to_datetime(months)
    close = pd.DataFrame(
        {
            "SPY": [100.0, 110.0, 121.0, 133.1][: len(months)],
            "VOO": [50.0, 55.0, 60.5, 66.55][: len(months)],
        },
        index=idx,
    )
    return pd.concat({"Close": close}, axis=1)


def _patch_clock(monkeypatch, run_date: date | None = None) -> None:
    monkeypatch.setattr("main.live_decision_asof", lambda today=None: DECISION)
    stamp = run_date or date(2026, 11, 23)

    class _FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(stamp.year, stamp.month, stamp.day)

    monkeypatch.setattr("main.datetime", _FixedDatetime)


def _patch_downstream(monkeypatch, captured: dict) -> None:
    _patch_clock(monkeypatch)
    monkeypatch.setattr("main._load_wash_restricted_tickers", lambda: [])

    def _kalman(prices, factors_pit):
        captured["factors"] = factors_pit.copy()
        captured["kalman"] = True
        return {}

    monkeypatch.setattr("main.run_kalman_filter_regressions", _kalman)
    monkeypatch.setattr(
        "main.generate_factor_forecasts",
        lambda *args, **kwargs: {"predictions": {"Mkt_RF": 0.01}},
    )
    picks = pd.DataFrame(
        {
            "Ticker": ["SPY"],
            "Total_Expected_Return_3M": [0.02],
            "Volatility": [0.04],
            "Target_Weight": [1.0],
        }
    )
    betas = pd.DataFrame({"Ticker": ["SPY"], "Mkt_RF": [1.0]})
    monkeypatch.setattr(
        "main.score_and_rank_funds",
        lambda **kwargs: (picks, betas, picks),
    )
    monkeypatch.setattr("main.composites_from_scores_df", lambda frame: {})
    monkeypatch.setattr(
        "main.portfolio_expected_metrics",
        lambda *args, **kwargs: (0.02, 0.04, 0.5),
    )
    monkeypatch.setattr(
        "main.run_realism_diagnostics",
        lambda **kwargs: {"severity": "ok", "flags": [], "meta": {}},
    )
    monkeypatch.setattr("main.format_realism_report", lambda report: "ok")
    monkeypatch.setattr(
        "main.realism_metric_records",
        lambda report, execution_date: [],
    )

    def _export(**kwargs):
        captured["export"] = kwargs

    monkeypatch.setattr("main.export_to_supabase", _export)
    monkeypatch.setattr(
        "main.run_paper_portfolio_step",
        lambda *args, **kwargs: {"strategy_value": 1.0, "voo_value": 1.0, "net_taxable": 0.0, "run_count": 1},
    )


def _staleness_rows(exported: dict) -> list[dict]:
    return [
        row
        for row in exported.get("extra_records") or []
        if row.get("data_type") == "data_staleness"
    ]


def test_live_decision_asof_is_the_current_calendar_month():
    assert live_decision_asof(date(2026, 11, 23)) == DECISION
    assert live_decision_asof("2026-11-01") == DECISION


def test_current_month_decision_keeps_the_previous_factor_month():
    idx = pd.period_range("2026-06", "2026-10", freq="M")
    factors = pd.DataFrame({"Mkt_RF": range(len(idx))}, index=idx, dtype=float)
    pit = ken_french_asof(factors, live_decision_asof(date(2026, 11, 23)))
    assert pit.index.max() == pd.Period("2026-10", freq="M")
    # Dating the decision at the newest factor month drops that month again.
    lagged_twice = ken_french_asof(factors, factors.index.max())
    assert lagged_twice.index.max() == pd.Period("2026-09", freq="M")


def test_staleness_uses_publish_schedule_not_flat_month_caps():
    asof = DECISION
    run_day = "2026-11-23"
    assert ken_french_expected_latest_month(asof, run_day) == pd.Period("2026-09", freq="M")
    fresh_factors = _panel("2026-09", ["Mkt_RF"], "live")
    stale_factors = _panel("2026-08", ["Mkt_RF"], "cache")
    # monthly_end through Oct so STLFSI4 (lag 1) meets Nov expected; CPI lag-2
    # only needs Sep and is also covered.
    fresh_macro = _macro_panel("2026-10", daily_end="2026-11")
    stale_macro = _macro_panel("2026-08", daily_end="2026-11")
    assert data_staleness_records(fresh_factors, fresh_macro, asof, run_day) == []
    factor_rows = data_staleness_records(stale_factors, fresh_macro, asof, run_day)
    assert [row["ticker_or_factor"] for row in factor_rows] == ["factors:cache"]
    assert factor_rows[0]["data_type"] == "data_staleness"
    assert factor_rows[0]["value"] == pytest.approx(3.0)
    macro_rows = data_staleness_records(fresh_factors, stale_macro, asof, run_day)
    # STLFSI4 lag 1 is farther behind expected than CPI lag 2 when both end in Aug.
    assert macro_rows[0]["ticker_or_factor"] == "macro:STLFSI4"
    assert macro_rows[0]["value"] == pytest.approx(3.0)


def test_staleness_falls_back_to_the_index_without_attrs():
    factors = pd.DataFrame(
        {"Mkt_RF": [0.01, 0.02, 0.03]},
        index=pd.period_range("2026-06", "2026-08", freq="M"),
    )
    macro = _macro_panel("2026-08", daily_end="2026-10")
    rows = data_staleness_records(factors, macro, DECISION, "2026-11-23")
    tickers = {row["ticker_or_factor"] for row in rows}
    assert "factors:unknown" in tickers
    assert any(row["ticker_or_factor"].startswith("macro:") for row in rows)


def test_warn_stale_factors_when_behind_expected_month(capsys):
    assert (
        warn_stale_factors(_panel("2026-09", ["Mkt_RF"], "live"), DECISION, "2026-11-23")
        is False
    )
    assert capsys.readouterr().out == ""
    assert (
        warn_stale_factors(_panel("2026-08", ["Mkt_RF"], "cache"), DECISION, "2026-11-23")
        is True
    )
    message = capsys.readouterr().out
    assert "WARNING" in message
    assert "2026-08" in message
    assert "expected 2026-09" in message


def test_fail_on_stale_data_defaults_true():
    assert config.FAIL_ON_STALE_DATA is True
    assert config.FACTOR_STALE_AFTER_MONTHS == 2
    assert config.MACRO_STALE_AFTER_MONTHS == 1


def test_fetch_etf_returns_drops_unfinished_current_month(monkeypatch):
    monkeypatch.setattr(
        "modules.data_ingestion.live_decision_asof",
        lambda today=None: DECISION,
    )
    monkeypatch.setattr(
        "modules.data_ingestion.yf.download",
        lambda *args, **kwargs: _yahoo_bars(
            ["2026-08-01", "2026-09-01", "2026-10-01", "2026-11-01"]
        ),
    )
    returns = fetch_etf_returns(["SPY", "VOO"])
    assert returns.index.max() == pd.Period("2026-10", freq="M")
    assert pd.Period("2026-11", freq="M") not in returns.index
    assert float(returns.loc[pd.Period("2026-09", freq="M"), "SPY"]) == pytest.approx(0.10)
    assert float(returns.loc[pd.Period("2026-10", freq="M"), "SPY"]) == pytest.approx(0.10)


def test_fetch_etf_returns_keeps_a_completed_last_month(monkeypatch):
    monkeypatch.setattr(
        "modules.data_ingestion.live_decision_asof",
        lambda today=None: DECISION,
    )
    monkeypatch.setattr(
        "modules.data_ingestion.yf.download",
        lambda *args, **kwargs: _yahoo_bars(["2026-08-01", "2026-09-01", "2026-10-01"]),
    )
    returns = fetch_etf_returns(["SPY", "VOO"])
    assert returns.index.max() == pd.Period("2026-10", freq="M")
    assert len(returns) == 2


def _block_network(monkeypatch) -> None:
    def _no_network(*args, **kwargs):
        raise AssertionError("network fetch attempted")

    monkeypatch.setattr("modules.data_ingestion._http_get", _no_network)


def test_fetch_ken_french_factors_live_attrs(monkeypatch, tmp_path):
    _block_network(monkeypatch)
    monkeypatch.setattr(
        "modules.data_ingestion.FACTORS_CACHE_PATH",
        str(tmp_path / "factors.csv"),
    )
    idx = pd.period_range("2026-08", periods=3, freq="M")
    ff5 = pd.DataFrame(
        {
            "Mkt-RF": [1.0, 2.0, -1.0],
            "SMB": [0.1, 0.1, 0.1],
            "HML": [0.1, 0.1, 0.1],
            "RMW": [0.1, 0.1, 0.1],
            "CMA": [0.1, 0.1, 0.1],
            "RF": [0.3, 0.3, 0.3],
        },
        index=idx,
    )
    mom = pd.DataFrame({"Mom": [0.4, 0.5, 0.6]}, index=idx)

    def _reader(name, *args, **kwargs):
        if "Momentum" in name:
            return {0: mom.copy()}
        return {0: ff5.copy()}

    monkeypatch.setattr("modules.data_ingestion.web.DataReader", _reader)
    factors = fetch_ken_french_factors("2026-01-01")
    assert factors.attrs["source"] == "live"
    assert factors.attrs["latest_month"] == pd.Period("2026-10", freq="M")
    assert float(factors.loc[pd.Period("2026-10", freq="M"), "Mkt_RF"]) == pytest.approx(-0.01)


def test_fetch_ken_french_factors_direct_zip_is_live(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "modules.data_ingestion.FACTORS_CACHE_PATH",
        str(tmp_path / "factors.csv"),
    )
    ff5_zip = _zip_csv("ff5.csv", FF5_CSV)
    mom_zip = _zip_csv("mom.csv", MOM_CSV)

    def _reader(*args, **kwargs):
        raise RuntimeError("dartmouth datareader down")

    def _http(url, timeout=60):
        if "Momentum" in url:
            return mom_zip
        if "5_Factors" in url:
            return ff5_zip
        raise AssertionError(f"unexpected url {url}")

    monkeypatch.setattr("modules.data_ingestion.web.DataReader", _reader)
    monkeypatch.setattr("modules.data_ingestion._http_get", _http)
    factors = fetch_ken_french_factors("2026-01-01")
    assert factors.attrs["source"] == "live"
    assert factors.attrs["latest_month"] == pd.Period("2026-10", freq="M")


def test_fetch_ken_french_factors_wayback_attrs(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "modules.data_ingestion.FACTORS_CACHE_PATH",
        str(tmp_path / "factors.csv"),
    )
    ff5_zip = _zip_csv("ff5.csv", FF5_CSV)
    mom_zip = _zip_csv("mom.csv", MOM_CSV)

    def _reader(*args, **kwargs):
        raise RuntimeError("dartmouth datareader down")

    def _http(url, timeout=60):
        if "web.archive.org" not in url:
            raise OSError("dartmouth zip down")
        if "Momentum" in url:
            return mom_zip
        return ff5_zip

    monkeypatch.setattr("modules.data_ingestion.web.DataReader", _reader)
    monkeypatch.setattr("modules.data_ingestion._http_get", _http)
    monkeypatch.setattr(
        "modules.data_ingestion._wayback_closest_url",
        lambda url: f"https://web.archive.org/web/20261101120000id_/{url}",
    )
    factors = fetch_ken_french_factors("2026-01-01")
    assert factors.attrs["source"] == "wayback"
    assert factors.attrs["latest_month"] == pd.Period("2026-10", freq="M")


def test_fetch_ken_french_factors_cache_attrs(monkeypatch, tmp_path):
    cache = tmp_path / "factors.csv"
    pd.DataFrame(
        {
            "Date": ["2026-07", "2026-08"],
            "Mkt_RF": [0.01, -0.02],
            "SMB": [0.0, 0.0],
            "HML": [0.0, 0.0],
            "RMW": [0.0, 0.0],
            "CMA": [0.0, 0.0],
            "RF": [0.003, 0.003],
            "WML": [0.01, 0.02],
        }
    ).to_csv(cache, index=False)
    monkeypatch.setattr("modules.data_ingestion.FACTORS_CACHE_PATH", str(cache))

    def _reader(*args, **kwargs):
        raise RuntimeError("dartmouth datareader down")

    def _http(url, timeout=60):
        raise OSError("no network")

    monkeypatch.setattr("modules.data_ingestion.web.DataReader", _reader)
    monkeypatch.setattr("modules.data_ingestion._http_get", _http)
    factors = fetch_ken_french_factors("2026-01-01")
    assert factors.attrs["source"] == "cache"
    assert factors.attrs["latest_month"] == pd.Period("2026-08", freq="M")


def test_fetch_macro_indicators_live_and_cache_attrs(monkeypatch, tmp_path):
    live_cache = tmp_path / "macro_live.csv"
    monkeypatch.setattr("modules.data_ingestion.MACRO_CACHE_PATH", str(live_cache))
    _block_network(monkeypatch)

    def _reader(*args, **kwargs):
        idx = pd.bdate_range("2026-08-03", "2026-10-30")
        data = {
            ticker: [100.0 + i for i in range(len(idx))]
            for ticker in config.MACRO_FRED_SERIES
        }
        return pd.DataFrame(data, index=idx)

    monkeypatch.setattr("modules.data_ingestion.web.DataReader", _reader)
    live = fetch_macro_indicators("2026-01-01")
    assert live.attrs["source"] == "live"
    assert live.attrs["latest_month"] == pd.Period("2026-10", freq="M")

    cache = tmp_path / "macro_cache.csv"
    pd.DataFrame(
        {
            "DATE": ["2026-08", "2026-09"],
            "vix": [15.0, 16.0],
            "yield_curve_slope": [0.1, 0.2],
        }
    ).to_csv(cache, index=False)
    monkeypatch.setattr("modules.data_ingestion.MACRO_CACHE_PATH", str(cache))

    def _down(*args, **kwargs):
        raise RuntimeError("fred down")

    monkeypatch.setattr("modules.data_ingestion.web.DataReader", _down)
    cached = fetch_macro_indicators("2026-01-01")
    assert cached.attrs["source"] == "cache"
    assert cached.attrs["latest_month"] == pd.Period("2026-09", freq="M")


def test_main_keeps_previous_factor_month_and_publishes(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    captured: dict = {}
    _patch_downstream(monkeypatch, captured)
    factors = _panel("2026-10", ["Mkt_RF", "SMB", "HML", "RMW", "CMA", "WML"], "live")
    macro = _macro_panel("2026-10", daily_end="2026-11")
    monkeypatch.setattr(
        "main.fetch_all_data",
        lambda *args, **kwargs: (pd.DataFrame(), factors, macro),
    )
    main()
    assert captured["factors"].index.max() == pd.Period("2026-10", freq="M")
    assert _staleness_rows(captured["export"]) == []
    output = capsys.readouterr().out
    assert "asof 2026-11 → factors through 2026-10" in output
    assert "WARNING" not in output
    assert "data_staleness" not in output


def test_main_exits_before_write_when_factors_are_stale(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    _patch_clock(monkeypatch, date(2026, 11, 23))
    factors = _panel("2026-08", ["Mkt_RF"], "cache")
    macro = _macro_panel("2026-10", daily_end="2026-11")
    monkeypatch.setattr(
        "main.fetch_all_data",
        lambda *args, **kwargs: (pd.DataFrame(), factors, macro),
    )

    def _boom(*args, **kwargs):
        raise AssertionError("pipeline continued past stale inputs")

    monkeypatch.setattr("main.run_kalman_filter_regressions", _boom)
    monkeypatch.setattr("main.export_to_supabase", _boom)
    monkeypatch.setattr("main.run_paper_portfolio_step", _boom)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    assert not (tmp_path / "data" / "realism").exists()
    output = capsys.readouterr().out
    assert "WARNING" in output
    assert "expected 2026-09" in output
    assert "data_staleness factors:cache" in output
    assert "age_months=3.0" in output
    assert "No artifact, Supabase, or paper write" in output


def test_main_exits_when_macro_is_more_than_one_month_stale(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    _patch_clock(monkeypatch, date(2026, 11, 23))
    factors = _panel("2026-10", ["Mkt_RF"], "live")
    macro = _macro_panel("2026-08", daily_end="2026-11", source="wayback")
    monkeypatch.setattr(
        "main.fetch_all_data",
        lambda *args, **kwargs: (pd.DataFrame(), factors, macro),
    )
    monkeypatch.setattr(
        "main.run_kalman_filter_regressions",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("continued")),
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    output = capsys.readouterr().out
    assert "data_staleness macro:STLFSI4" in output
    assert not (tmp_path / "data" / "realism").exists()


def test_main_exports_staleness_when_flag_is_off(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "FAIL_ON_STALE_DATA", False)
    captured: dict = {}
    _patch_downstream(monkeypatch, captured)
    factors = _panel("2026-08", ["Mkt_RF"], "cache")
    macro = _macro_panel("2026-10", daily_end="2026-11")
    monkeypatch.setattr(
        "main.fetch_all_data",
        lambda *args, **kwargs: (pd.DataFrame(), factors, macro),
    )
    main()
    rows = _staleness_rows(captured["export"])
    assert [row["ticker_or_factor"] for row in rows] == ["factors:cache"]
    assert rows[0]["value"] == pytest.approx(3.0)
    assert rows[0]["data_type"] == "data_staleness"
    output = capsys.readouterr().out
    assert "WARNING" in output
    assert "FAIL_ON_STALE_DATA is off" in output
    # Newest published month is kept. Dating the decision at that month would drop it.
    assert captured["factors"].index.max() == pd.Period("2026-08", freq="M")


def test_dec_2026_before_release_factors_through_september_are_fresh():
    asof = live_decision_asof(date(2026, 12, 6))
    run_day = "2026-12-06"
    assert asof == pd.Period("2026-12", freq="M")
    assert ken_french_expected_latest_month(asof, run_day) == pd.Period("2026-09", freq="M")
    factors = _panel("2026-09", ["Mkt_RF"], "live")
    # monthly_end through Nov so STLFSI4 (lag 1) meets expected Nov; CPI/M2/INDPRO
    # may be ahead of live FRED in the fixture and still count as fresh.
    macro = _macro_panel("2026-11", daily_end="2026-12")
    assert data_staleness_records(factors, macro, asof, run_day) == []
    assert warn_stale_factors(factors, asof, run_day) is False


@pytest.mark.parametrize("end", ["2026-08", "2026-07"])
def test_dec_2026_before_release_refuses_older_factor_months(end):
    asof = live_decision_asof(date(2026, 12, 6))
    factors = _panel(end, ["Mkt_RF"], "cache")
    macro = _macro_panel("2026-11", daily_end="2026-12")
    rows = data_staleness_records(factors, macro, asof, "2026-12-06")
    assert [row["ticker_or_factor"] for row in rows] == ["factors:cache"]


def test_dec_2026_after_release_factors_through_september_are_stale():
    asof = live_decision_asof(date(2026, 12, 21))
    run_day = "2026-12-21"
    assert ken_french_expected_latest_month(asof, run_day) == pd.Period("2026-10", freq="M")
    factors = _panel("2026-09", ["Mkt_RF"], "live")
    macro = _macro_panel("2026-11", daily_end="2026-12")
    rows = data_staleness_records(factors, macro, asof, run_day)
    assert rows[0]["ticker_or_factor"] == "factors:live"
    assert warn_stale_factors(factors, asof, run_day) is True


def test_fetch_macro_keeps_partial_months_when_lag_series_are_nan(monkeypatch, tmp_path):
    """Joint dropna must not hide Dec market prints when CPI/M2/INDPRO are still NaN."""
    cache = tmp_path / "macro_partial.csv"
    monkeypatch.setattr("modules.data_ingestion.MACRO_CACHE_PATH", str(cache))
    _block_network(monkeypatch)

    def _reader(*args, **kwargs):
        idx = pd.bdate_range("2026-09-01", "2026-12-08")
        frame = pd.DataFrame(index=idx)
        for ticker in config.MACRO_FRED_SERIES:
            if ticker in ("CPIAUCSL", "M2SL", "INDPRO"):
                # Levels only through October; Nov/Dec stay NaN after pct_change.
                frame[ticker] = [
                    100.0 + i if stamp.month <= 10 else float("nan")
                    for i, stamp in enumerate(idx)
                ]
            elif ticker == "STLFSI4":
                frame[ticker] = [
                    -0.5 if stamp.month <= 11 else float("nan") for stamp in idx
                ]
            else:
                frame[ticker] = [10.0 + i * 0.01 for i in range(len(idx))]
        return frame

    monkeypatch.setattr("modules.data_ingestion.web.DataReader", _reader)
    live = fetch_macro_indicators("2026-01-01")
    assert live.index.max() == pd.Period("2026-12", freq="M")
    assert pd.isna(live.loc[pd.Period("2026-12", freq="M"), "cpi_inflation"])
    assert pd.notna(live.loc[pd.Period("2026-12", freq="M"), "vix"])

    asof = live_decision_asof(date(2026, 12, 6))
    factors = _panel("2026-09", ["Mkt_RF"], "live")
    assert data_staleness_records(factors, live, asof, "2026-12-06") == []


def test_attach_bond_factors_preserves_ken_french_source(monkeypatch):
    factors = _panel("2026-09", ["Mkt_RF", "RF"], "live")
    bonds = pd.DataFrame(
        {"TERM": [0.01, 0.02], "DEF": [0.0, 0.0]},
        index=pd.period_range("2026-08", "2026-09", freq="M"),
    )

    monkeypatch.setattr("modules.data_ingestion.fetch_bond_factors", lambda *args, **kwargs: bonds)
    from modules.data_ingestion import _attach_bond_factors

    merged = _attach_bond_factors(factors, "2026-01-01")
    assert merged.attrs["source"] == "live"
    assert merged.attrs["latest_month"] == pd.Period("2026-09", freq="M")
