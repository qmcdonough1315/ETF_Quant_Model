"""ALFRED vintage selection. No network."""

from __future__ import annotations

import json
import sys

import pandas as pd
import pytest

import modules.point_in_time as point_in_time
from modules.data_ingestion import (
    _parse_vintage_observations,
    _redact_secret,
    fetch_macro_vintages,
    macro_vintage_source,
    vintage_query_params,
)
from modules.point_in_time import macro_asof
from run_walkforward_backtest import main, run_walkforward_backtest


def _cpi_vintages() -> pd.DataFrame:
    """December–February CPI prints, including revisions published later."""
    return pd.DataFrame(
        [
            {
                "series_id": "CPIAUCSL",
                "date": "2019-12-01",
                "realtime_start": "2020-01-14",
                "realtime_end": "9999-12-31",
                "value": 100.0,
            },
            {
                "series_id": "CPIAUCSL",
                "date": "2020-01-01",
                "realtime_start": "2020-02-13",
                "realtime_end": "2020-04-09",
                "value": 110.0,
            },
            {
                "series_id": "CPIAUCSL",
                "date": "2020-01-01",
                "realtime_start": "2020-04-10",
                "realtime_end": "9999-12-31",
                "value": 150.0,
            },
            {
                "series_id": "CPIAUCSL",
                "date": "2020-02-01",
                "realtime_start": "2020-03-11",
                "realtime_end": "2020-05-11",
                "value": 112.0,
            },
            {
                "series_id": "CPIAUCSL",
                "date": "2020-02-01",
                "realtime_start": "2020-05-12",
                "realtime_end": "9999-12-31",
                "value": 180.0,
            },
        ]
    )


def _market() -> pd.DataFrame:
    # Revised CPI levels already turned into percent changes — the leaky slice.
    return pd.DataFrame(
        {
            "cpi_inflation": [0.99, 0.99, 0.99],
            "yield_curve_slope": [0.40, 0.50, 0.60],
            "credit_spread": [1.1, 1.2, 1.3],
            "financial_stress": [-0.1, -0.2, -0.3],
            "usd_index": [0.01, 0.02, 0.03],
            "wti_oil": [0.01, -0.02, 0.03],
            "real_yield_10y": [0.30, 0.40, 0.50],
            "vix": [12.0, 18.0, 99.0],
        },
        index=pd.to_datetime(["2020-01-01", "2020-02-01", "2020-04-01"]),
    )


def test_macro_asof_hides_revision_published_after_current_date():
    current = pd.Timestamp("2020-03-31")
    pit = macro_asof(_cpi_vintages(), current, market=_market())

    jan = pd.Timestamp("2020-01-01")
    feb = pd.Timestamp("2020-02-01")
    april = pd.Timestamp("2020-04-01")
    # January first print 110 vs December 100. The April 10 revision to 150
    # would have made this 0.50, and would also change February's base.
    assert pit.loc[jan, "cpi_inflation"] == pytest.approx(110.0 / 100.0 - 1.0)
    assert pit.loc[feb, "cpi_inflation"] == pytest.approx(112.0 / 110.0 - 1.0)
    assert april not in pit.index
    assert abs(float(pit.loc[jan, "cpi_inflation"]) - 0.99) > 0.1
    assert not any(abs(float(v) - 0.50) < 1e-9 for v in pit["cpi_inflation"].dropna())

    # Unrevised market series stay on the ordinary slice through current_date.
    assert pit.loc[feb, "vix"] == pytest.approx(18.0)
    assert pit.loc[feb, "yield_curve_slope"] == pytest.approx(0.50)
    assert pit.loc[feb, "credit_spread"] == pytest.approx(1.2)
    assert pit.loc[feb, "financial_stress"] == pytest.approx(-0.2)
    assert pit.loc[feb, "usd_index"] == pytest.approx(0.02)
    assert pit.loc[feb, "wti_oil"] == pytest.approx(-0.02)
    assert pit.loc[feb, "real_yield_10y"] == pytest.approx(0.40)
    assert pit.loc[jan, "vix"] == pytest.approx(12.0)


def test_macro_asof_uses_revision_once_it_is_public():
    later = macro_asof(_cpi_vintages(), pd.Timestamp("2020-04-30"))
    jan = pd.Timestamp("2020-01-01")
    feb = pd.Timestamp("2020-02-01")
    assert later.loc[jan, "cpi_inflation"] == pytest.approx(150.0 / 100.0 - 1.0)
    # February's own revision is still in May, so the April decision keeps 112
    # on the revised January base.
    assert later.loc[feb, "cpi_inflation"] == pytest.approx(112.0 / 150.0 - 1.0)
    assert abs(float(later.loc[feb, "cpi_inflation"]) - (180.0 / 150.0 - 1.0)) > 1e-6


def test_macro_asof_accepts_period_index_used_by_backtest_engine():
    market = _market()
    market.index = market.index.to_period("M")
    pit = macro_asof(_cpi_vintages(), pd.Period("2020-03", freq="M"), market=market)
    feb = pd.Period("2020-02", freq="M")
    assert pit.loc[feb, "cpi_inflation"] == pytest.approx(112.0 / 110.0 - 1.0)
    assert pit.loc[feb, "vix"] == pytest.approx(18.0)
    assert pd.Period("2020-04", freq="M") not in pit.index


def test_month_start_bar_includes_releases_later_that_month():
    """Walk-forward labels months on day 1. That bar is a month-end decision."""
    labeled = macro_asof(_cpi_vintages(), pd.Timestamp("2020-03-01"))
    month_end = macro_asof(_cpi_vintages(), pd.Timestamp("2020-03-31"))
    feb = pd.Timestamp("2020-02-01")
    assert labeled.loc[feb, "cpi_inflation"] == pytest.approx(
        month_end.loc[feb, "cpi_inflation"]
    )
    # March 11 first print of February is in; the April revision is not.
    assert labeled.loc[feb, "cpi_inflation"] == pytest.approx(112.0 / 110.0 - 1.0)


def test_mid_month_date_does_not_see_a_later_revision_that_month():
    vintages = pd.DataFrame(
        [
            {
                "series_id": "CPIAUCSL",
                "date": "2019-12-01",
                "realtime_start": "2020-01-14",
                "value": 100.0,
            },
            {
                "series_id": "CPIAUCSL",
                "date": "2020-01-01",
                "realtime_start": "2020-02-13",
                "value": 110.0,
            },
            {
                "series_id": "CPIAUCSL",
                "date": "2020-01-01",
                "realtime_start": "2020-03-20",
                "value": 150.0,
            },
        ]
    )
    jan = pd.Timestamp("2020-01-01")
    mid = macro_asof(vintages, pd.Timestamp("2020-03-15"))
    end = macro_asof(vintages, pd.Timestamp("2020-03-31"))
    assert mid.loc[jan, "cpi_inflation"] == pytest.approx(0.10)
    assert end.loc[jan, "cpi_inflation"] == pytest.approx(0.50)


def test_parse_vintage_observations_keeps_revisions_and_open_realtime_end():
    frame = _parse_vintage_observations(
        [
            {
                "date": "2020-01-01",
                "realtime_start": "2020-02-13",
                "realtime_end": "2020-04-09",
                "value": "110",
            },
            {
                "date": "2020-01-01",
                "realtime_start": "2020-04-10",
                "realtime_end": "9999-12-31",
                "value": "150",
            },
            {
                "date": "2020-02-01",
                "realtime_start": "2020-03-11",
                "realtime_end": "2020-03-11",
                "value": ".",
            },
        ],
        "cpiaucsl",
    )
    assert list(frame["value"]) == [110.0, 150.0]
    assert frame["series_id"].eq("CPIAUCSL").all()
    assert frame["realtime_end"].tolist() == ["2020-04-09", "9999-12-31"]


def test_vintage_query_params_set_realtime_window_without_api_key():
    params = vintage_query_params("1995-12-01", "1996-01-01", "1996-12-31", offset=0)
    assert params["realtime_start"] == "1996-01-01"
    assert params["realtime_end"] == "1996-12-31"
    assert params["observation_start"] == "1995-12-01"
    assert params["output_type"] == 1
    assert "api_key" not in params


def test_redact_secret_strips_api_key():
    text = _redact_secret("GET /fred?api_key=super-secret failed", "super-secret")
    assert "super-secret" not in text
    assert "REDACTED" in text


def test_fetch_macro_vintages_without_key_does_not_call_network(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("FRED_API_KEY", raising=False)

    def _no_network(*_args, **_kwargs):
        raise AssertionError("FRED was called without an API key")

    monkeypatch.setattr("modules.data_ingestion._http_get", _no_network)
    cache = tmp_path / "macro_vintages.csv"
    empty = fetch_macro_vintages("1996-01-01", cache_path=cache, api_key="")
    assert empty.empty
    assert empty.attrs["macro_vintage_source"] == "revised_fallback"
    assert macro_vintage_source(empty) == "revised_fallback"
    message = capsys.readouterr().out
    assert "WARNING" in message
    assert "FRED_API_KEY" in message

    cache.write_text(
        "series_id,date,realtime_start,realtime_end,value\n"
        "CPIAUCSL,2019-12-01,2020-01-14,9999-12-31,100\n"
        "CPIAUCSL,2020-01-01,2020-02-13,2020-04-09,110\n"
        "CPIAUCSL,2020-01-01,2020-04-10,9999-12-31,150\n",
        encoding="utf-8",
    )
    cached = fetch_macro_vintages("1996-01-01", cache_path=cache, api_key="")
    assert len(cached) == 3
    assert cached.attrs["macro_vintage_source"] == "alfred_cache"
    assert macro_vintage_source(cached) == "alfred_cache"
    cached_message = capsys.readouterr().out
    assert "WARNING" in cached_message
    assert "FRED_API_KEY" in cached_message
    pit = macro_asof(cached, pd.Timestamp("2020-03-31"))
    assert pit.loc[pd.Timestamp("2020-01-01"), "cpi_inflation"] == pytest.approx(0.10)


def _observations_page(series_id: str, api_key: str, params: dict) -> dict:
    assert "api_key" not in params
    if series_id != "CPIAUCSL" or params.get("offset", 0):
        return {"observations": [], "count": 0}
    return {
        "observations": [
            {
                "date": "2020-01-01",
                "realtime_start": "2020-02-13",
                "realtime_end": "9999-12-31",
                "value": "110",
            }
        ],
        "count": 1,
    }


def test_fetch_macro_vintages_live_download_is_alfred_live(monkeypatch, tmp_path):
    monkeypatch.setattr("modules.data_ingestion._fred_observations_page", _observations_page)
    cache = tmp_path / "macro_vintages.csv"
    got = fetch_macro_vintages("2020-01-01", cache_path=cache, api_key="live-key")
    assert not got.empty
    assert got.attrs["macro_vintage_source"] == "alfred_live"
    assert macro_vintage_source(got) == "alfred_live"
    stored = cache.read_text(encoding="utf-8")
    assert "live-key" not in stored
    assert "CPIAUCSL" in stored


def test_fetch_macro_vintages_download_failure_labels_cache_or_revised(monkeypatch, tmp_path, capsys):
    def _boom(series_id: str, api_key: str, params: dict) -> dict:
        raise RuntimeError(f"{series_id} blew up with {api_key}")

    monkeypatch.setattr("modules.data_ingestion._fred_observations_page", _boom)
    cache = tmp_path / "macro_vintages.csv"
    empty = fetch_macro_vintages("1996-01-01", cache_path=cache, api_key="secret-key")
    assert empty.empty
    assert empty.attrs["macro_vintage_source"] == "revised_fallback"
    failed = capsys.readouterr().out
    assert "secret-key" not in failed
    assert "WARNING" in failed

    cache.write_text(
        "series_id,date,realtime_start,realtime_end,value\n"
        "CPIAUCSL,2020-01-01,2020-02-13,9999-12-31,110\n",
        encoding="utf-8",
    )
    cached = fetch_macro_vintages("1996-01-01", cache_path=cache, api_key="secret-key")
    assert len(cached) == 1
    assert cached.attrs["macro_vintage_source"] == "alfred_cache"
    assert "secret-key" not in capsys.readouterr().out


def _exit_code(exc: SystemExit) -> int:
    """SystemExit('message') is process status 1; an int code is itself."""
    if exc.code is None:
        return 0
    if isinstance(exc.code, int):
        return exc.code
    return 1


def _isolate_missing_vintages(monkeypatch, tmp_path):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    cache = tmp_path / "macro_vintages.csv"
    monkeypatch.setattr("modules.data_ingestion.MACRO_VINTAGES_CACHE_PATH", str(cache))

    def _no_network(*_args, **_kwargs):
        raise AssertionError("FRED was called without an API key")

    monkeypatch.setattr("modules.data_ingestion._http_get", _no_network)
    return cache


def _walkforward_panel():
    dates = pd.to_datetime(["2020-01-31", "2020-02-29", "2020-03-31", "2020-04-30"])
    prices = pd.DataFrame(
        {
            "AAA": [0.0, 0.10, -0.25, 0.20],
            "VOO": [0.0, 0.01, 0.01, 0.01],
            "JEPI": [0.0, 0.01, 0.01, 0.01],
            "VGT": [0.0, 0.01, 0.01, 0.01],
        },
        index=dates,
    )
    factors = pd.DataFrame(
        {"Mkt-RF": [0.01, 0.01, 0.01, 0.01], "RF": [0.001, 0.001, 0.001, 0.001]},
        index=dates,
    )
    macro = pd.DataFrame({"vix": [15.0, 16.0, 17.0, 18.0]}, index=dates)
    return prices, factors, macro


def _patch_offline_prices(monkeypatch):
    monkeypatch.setattr(
        "run_walkforward_backtest.fetch_all_data",
        lambda *_args, **_kwargs: _walkforward_panel(),
    )
    monkeypatch.setattr("run_walkforward_backtest.universe_asof", lambda *_a, **_k: ["AAA"])


def _run_offline(period_id: str, tmp_path, **kwargs):
    return run_walkforward_backtest(
        start_date="2020-01-31",
        end_date="2020-04-30",
        initial_capital=10_000.0,
        rebalance_step_months=1,
        risk_free_rate=0.0,
        cost_bps_one_way=0.0,
        period_id=period_id,
        universe=["AAA"],
        fail_on_error=False,
        artifact_dir=tmp_path,
        exit_rule="calendar_3m",
        **kwargs,
    )


@pytest.mark.parametrize("period_id", ["HOLD_OUT", "FULL"])
def test_report_periods_exit_when_vintages_are_missing(monkeypatch, tmp_path, period_id):
    _isolate_missing_vintages(monkeypatch, tmp_path)
    called = {"n": 0}

    def _prices(*_args, **_kwargs):
        called["n"] += 1
        raise AssertionError("price history was fetched after a vintage refusal")

    monkeypatch.setattr("run_walkforward_backtest.fetch_all_data", _prices)
    with pytest.raises(SystemExit) as exc:
        run_walkforward_backtest(
            start_date="2020-01-31",
            end_date="2020-04-30",
            period_id=period_id,
            rebalance_step_months=1,
            universe=["AAA"],
            exit_rule="calendar_3m",
        )
    assert _exit_code(exc.value) == 1
    message = str(exc.value.code)
    assert "revised_fallback" in message
    assert "--allow-revised-macro" in message
    assert period_id in message
    assert called["n"] == 0


@pytest.mark.parametrize("period_id", ["HOLD_OUT", "FULL"])
def test_cli_report_periods_exit_1_without_vintages(monkeypatch, tmp_path, period_id):
    _isolate_missing_vintages(monkeypatch, tmp_path)

    def _prices(*_args, **_kwargs):
        raise AssertionError("price history was fetched after a vintage refusal")

    monkeypatch.setattr("run_walkforward_backtest.fetch_all_data", _prices)
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_walkforward_backtest.py", "--period", period_id],
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert _exit_code(exc.value) == 1
    assert "revised_fallback" in str(exc.value.code)


@pytest.mark.parametrize("period_id", ["HOLD_OUT", "FULL"])
def test_allow_revised_macro_records_revised_fallback(monkeypatch, tmp_path, capsys, period_id):
    _isolate_missing_vintages(monkeypatch, tmp_path)
    _patch_offline_prices(monkeypatch)
    results = _run_offline(period_id, tmp_path, allow_revised_macro=True)
    assert results.attrs["macro_vintage_source"] == "revised_fallback"
    summary = json.loads((tmp_path / period_id / "summary.json").read_text(encoding="utf-8"))
    assert summary["macro_vintage_source"] == "revised_fallback"
    assert "macro_vintage_source=revised_fallback" in capsys.readouterr().out


def test_cli_allow_revised_macro_records_revised_fallback(monkeypatch, tmp_path, capsys):
    _isolate_missing_vintages(monkeypatch, tmp_path)
    _patch_offline_prices(monkeypatch)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_walkforward_backtest.py",
            "--period",
            "HOLD_OUT",
            "--start",
            "2020-01-31",
            "--end",
            "2020-04-30",
            "--step-months",
            "1",
            "--cost-bps",
            "0",
            "--allow-revised-macro",
            "--no-fail-on-error",
            "--artifact-dir",
            str(tmp_path),
        ],
    )
    main()
    summary = json.loads((tmp_path / "HOLD_OUT" / "summary.json").read_text(encoding="utf-8"))
    assert summary["macro_vintage_source"] == "revised_fallback"
    printed = capsys.readouterr().out
    assert "macro_vintage_source=revised_fallback" in printed


def test_hold_out_uses_alfred_cache_without_the_fallback_flag(monkeypatch, tmp_path, capsys):
    cache = _isolate_missing_vintages(monkeypatch, tmp_path)
    cache.write_text(
        "series_id,date,realtime_start,realtime_end,value\n"
        "CPIAUCSL,2019-12-01,2020-01-14,9999-12-31,100\n"
        "CPIAUCSL,2020-01-01,2020-02-13,9999-12-31,110\n",
        encoding="utf-8",
    )
    _patch_offline_prices(monkeypatch)
    results = _run_offline("HOLD_OUT", tmp_path)
    assert results.attrs["macro_vintage_source"] == "alfred_cache"
    summary = json.loads((tmp_path / "HOLD_OUT" / "summary.json").read_text(encoding="utf-8"))
    assert summary["macro_vintage_source"] == "alfred_cache"
    assert "macro_vintage_source=alfred_cache" in capsys.readouterr().out


def test_covid_records_revised_fallback_without_the_flag(monkeypatch, tmp_path, capsys):
    _isolate_missing_vintages(monkeypatch, tmp_path)
    _patch_offline_prices(monkeypatch)
    results = _run_offline("COVID", tmp_path)
    assert results.attrs["macro_vintage_source"] == "revised_fallback"
    summary = json.loads((tmp_path / "COVID" / "summary.json").read_text(encoding="utf-8"))
    assert summary["macro_vintage_source"] == "revised_fallback"
    assert "macro_vintage_source=revised_fallback" in capsys.readouterr().out


def test_macro_asof_without_vintages_keeps_revised_slice_and_warns(capsys):
    point_in_time._WARNED_VINTAGE_GAPS.clear()
    market = _market()
    out = macro_asof(pd.DataFrame(), pd.Timestamp("2020-02-01"), market=market)
    assert out["cpi_inflation"].tolist() == [0.99, 0.99]
    assert out["vix"].tolist() == [12.0, 18.0]
    message = capsys.readouterr().out
    assert "WARNING" in message
    assert "revised" in message.lower()
