"""ALFRED vintage selection. No network."""

from __future__ import annotations

import pandas as pd
import pytest

import modules.point_in_time as point_in_time
from modules.data_ingestion import (
    _parse_vintage_observations,
    _redact_secret,
    fetch_macro_vintages,
    vintage_query_params,
)
from modules.point_in_time import macro_asof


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
    cached_message = capsys.readouterr().out
    assert "WARNING" in cached_message
    assert "FRED_API_KEY" in cached_message
    pit = macro_asof(cached, pd.Timestamp("2020-03-31"))
    assert pit.loc[pd.Timestamp("2020-01-01"), "cpi_inflation"] == pytest.approx(0.10)


def test_macro_asof_without_vintages_keeps_revised_slice_and_warns(capsys):
    point_in_time._WARNED_VINTAGE_GAPS.clear()
    market = _market()
    out = macro_asof(pd.DataFrame(), pd.Timestamp("2020-02-01"), market=market)
    assert out["cpi_inflation"].tolist() == [0.99, 0.99]
    assert out["vix"].tolist() == [12.0, 18.0]
    message = capsys.readouterr().out
    assert "WARNING" in message
    assert "revised" in message.lower()
