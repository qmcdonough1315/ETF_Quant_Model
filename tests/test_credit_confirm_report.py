"""Credit-confirmation report. Synthetic prices and OAS — no FRED, no Yahoo."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

import config
from modules.data_ingestion import _covers_start, _fred_history_label


def _load():
    path = Path(__file__).resolve().parents[1] / "scripts" / "credit_confirm_report.py"
    spec = importlib.util.spec_from_file_location("credit_confirm_report_under_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def report():
    return _load()


def _business_days(start: str, periods: int) -> pd.DatetimeIndex:
    return pd.bdate_range(start, periods=periods)


def _panel(report, *, oas_last: float, oas_1w: float, oas_4w: float):
    """30 sessions. VOO flat at 100. XLK finishes at 110, XLU at 90, XLB flat."""
    idx = _business_days("2026-09-01", 30)
    sessions = dict(report.WINDOWS)
    oas = pd.Series(4.00, index=idx)
    oas.iloc[-1] = oas_last
    oas.iloc[-(sessions["1w"] + 1)] = oas_1w
    oas.iloc[-(sessions["4w"] + 1)] = oas_4w
    xlk = pd.Series(100.0, index=idx)
    xlk.iloc[-1] = 110.0
    xlu = pd.Series(100.0, index=idx)
    xlu.iloc[-1] = 90.0
    xlb = pd.Series(100.0, index=idx)
    hyg = pd.Series(80.0, index=idx)
    hyg.iloc[-1] = 76.0
    ief = pd.Series(100.0, index=idx)
    prices = pd.DataFrame(
        {"XLK": xlk, "XLU": xlu, "XLB": xlb, "VOO": 100.0, "HYG": hyg, "IEF": ief},
        index=idx,
    )
    members = [
        ("Technology", "XLK"),
        ("Utilities / Infra / Clean Energy", "XLU"),
        ("Materials & Mining", "XLB"),
        ("Technology", "SMH"),
    ]
    return prices, oas, idx, members


def _row(table: pd.DataFrame, ticker: str, window: str) -> pd.Series:
    hit = table[(table["ticker"] == ticker) & (table["window"] == window)]
    assert len(hit) == 1
    return hit.iloc[0]


def test_sleeves_follow_config_categories(report):
    members = report.sleeve_members()
    assert [sleeve for sleeve, _ticker in members][:1] == ["Technology"]
    assert [ticker for _sleeve, ticker in members] == [
        ticker
        for sleeve in report.SLEEVES
        for ticker in config.ETF_CATEGORIES[sleeve]
    ]
    tickers = {ticker for _sleeve, ticker in members}
    assert "VOO" not in tickers
    assert "HYG" not in tickers
    assert "IEF" not in tickers
    for sleeve in report.SLEEVES:
        assert sleeve in config.ETF_CATEGORIES


def test_short_fred_history_is_not_proposed(report):
    short = pd.Series(3.5, index=_business_days("2023-04-03", 252))
    row = report.assess_series("BAMLC0A4CBBB", short)
    assert config.BACKTEST_PERIODS["FULL"]["start"] == "2019-01-31"
    assert _covers_start(short, "2019-01-31") is False
    assert row["propose_as_feature"] is False
    text = report.format_history([row], "2019-01-31")
    assert _fred_history_label("BAMLC0A4CBBB", short) in text
    assert "years" in text
    assert "shorter than the FULL backtest window (starts 2019-01-31)" in text
    assert "not proposed as a model feature" in text
    assert "eligible as a model feature" not in text


def test_history_covering_full_window_is_eligible(report):
    levels = pd.Series(
        [1.5, 1.6],
        index=pd.to_datetime(["2019-01-31", "2024-06-28"]),
    )
    row = report.assess_series("BAMLC0A0CM", levels)
    assert row["propose_as_feature"] is True
    text = report.format_history([row], report.full_backtest_start())
    assert "years" in text
    assert "covers the FULL backtest window (starts 2019-01-31)" in text
    assert "eligible as a model feature" in text
    assert "not proposed" not in text


def test_series_starting_the_month_after_full_is_short(report):
    levels = pd.Series(
        [1.0, 1.2],
        index=pd.to_datetime(["2019-02-01", "2024-06-28"]),
    )
    row = report.assess_series("BAMLC0A2CAA", levels)
    assert row["propose_as_feature"] is False
    assert "shorter than the FULL backtest window" in row["verdict"]


def test_series_that_ends_before_full_is_not_proposed(report):
    levels = pd.Series(
        [1.0, 1.1],
        index=pd.to_datetime(["2010-01-04", "2018-12-31"]),
    )
    row = report.assess_series("BAMLC0A0CM", levels)
    assert row["propose_as_feature"] is False
    assert "ends before the FULL backtest window (starts 2019-01-31)" in row["verdict"]
    assert "not proposed as a model feature" in row["verdict"]


def test_empty_series_prints_zero_years_and_is_not_proposed(report):
    row = report.assess_series("BAMLC0A2CAA", pd.Series(dtype="float64"))
    assert row["propose_as_feature"] is False
    assert "0.00 years" in row["label"]
    assert "not proposed as a model feature" in row["verdict"]


def test_flags_equity_up_credit_wider_on_the_matching_window(report):
    prices, oas, idx, members = _panel(report, oas_last=4.20, oas_1w=4.00, oas_4w=4.15)
    table = report.build_signal_table(prices, oas, members=members)
    sessions = dict(report.WINDOWS)
    one_week = _row(table, "XLK", "1w")
    four_week = _row(table, "XLK", "4w")
    assert one_week["as_of"] == idx[-1].date().isoformat()
    assert one_week["lookback_date"] == idx[-(sessions["1w"] + 1)].date().isoformat()
    assert four_week["lookback_date"] == idx[-(sessions["4w"] + 1)].date().isoformat()
    assert one_week["voo_return"] == pytest.approx(0.0)
    assert one_week["excess_vs_voo"] == pytest.approx(0.10)
    assert one_week["hy_oas_change_bp"] == pytest.approx(20.0)
    assert one_week["hyg_ief_ratio_change"] == pytest.approx(-0.05)
    assert one_week["flag"] == report.FLAG
    assert four_week["excess_vs_voo"] == pytest.approx(0.10)
    assert four_week["hy_oas_change_bp"] == pytest.approx(5.0)
    assert four_week["flag"] == ""
    assert _row(table, "XLU", "1w")["excess_vs_voo"] == pytest.approx(-0.10)
    assert _row(table, "XLU", "1w")["flag"] == ""
    assert _row(table, "XLB", "1w")["excess_vs_voo"] == pytest.approx(0.0)
    assert _row(table, "XLB", "1w")["flag"] == ""
    missing = _row(table, "SMH", "1w")
    assert pd.isna(missing["etf_return"])
    assert missing["flag"] == ""


def test_exact_10bp_widen_is_not_a_flag(report):
    idx = _business_days("2026-11-02", 8)
    oas = pd.Series(3.00, index=idx)
    oas.iloc[-1] = 3.10
    xlk = pd.Series(100.0, index=idx)
    xlk.iloc[-1] = 105.0
    prices = pd.DataFrame(
        {"XLK": xlk, "VOO": 100.0, "HYG": 80.0, "IEF": 100.0},
        index=idx,
    )
    table = report.build_signal_table(prices, oas, members=[("Technology", "XLK")])
    one_week = _row(table, "XLK", "1w")
    assert one_week["hy_oas_change_bp"] == pytest.approx(10.0)
    assert one_week["excess_vs_voo"] == pytest.approx(0.05)
    assert one_week["flag"] == ""
    assert _row(table, "XLK", "4w")["flag"] == ""
    assert pd.isna(_row(table, "XLK", "4w")["excess_vs_voo"])


def test_tighter_oas_is_not_a_flag(report):
    prices, oas, _idx, members = _panel(report, oas_last=3.80, oas_1w=4.00, oas_4w=4.00)
    table = report.build_signal_table(prices, oas, members=members)
    one_week = _row(table, "XLK", "1w")
    assert one_week["excess_vs_voo"] == pytest.approx(0.10)
    assert one_week["hy_oas_change_bp"] == pytest.approx(-20.0)
    assert one_week["flag"] == ""


def test_run_report_writes_dated_csv_and_prints_table(report, tmp_path, capsys):
    prices, oas, idx, members = _panel(report, oas_last=4.20, oas_1w=4.00, oas_4w=4.15)
    long = pd.Series([2.0, 2.2], index=pd.to_datetime(["2016-01-04", "2024-06-28"]))
    short = pd.Series(1.5, index=_business_days("2023-05-01", 40))
    levels = {
        "BAMLC0A0CM": long,
        "BAMLH0A0HYM2": oas,
        "BAMLC0A4CBBB": short,
        "BAMLC0A2CAA": pd.Series(dtype="float64"),
    }
    as_of = idx[-1].date().isoformat()
    path = report.output_path_for(as_of, tmp_path)
    table, written = report.run_report(
        prices,
        levels,
        output_path=path,
        members=members,
    )
    printed = capsys.readouterr().out
    assert written == path
    assert path.name == f"credit_confirm_{as_of}.csv"
    assert "FRED OAS history (FULL backtest window starts 2019-01-31)" in printed
    assert _fred_history_label("BAMLC0A0CM", long) in printed
    assert "eligible as a model feature" in printed
    assert "shorter than the FULL backtest window (starts 2019-01-31)" in printed
    assert "not proposed as a model feature" in printed
    assert "0.00 years" in printed
    assert report.FLAG in printed
    assert "XLK" in printed
    saved = pd.read_csv(path)
    flagged = saved[(saved["ticker"] == "XLK") & (saved["window"] == "1w")].iloc[0]
    assert flagged["flag"] == report.FLAG
    assert flagged["hy_oas_change_bp"] == pytest.approx(20.0)
    quiet = saved[(saved["ticker"] == "XLK") & (saved["window"] == "4w")].iloc[0]
    assert (quiet["flag"] if pd.notna(quiet["flag"]) else "") == ""
    # The weekly flag still uses a short HY series. It is not a backtest feature.
    hy = report.assess_series("BAMLH0A0HYM2", oas)
    assert hy["propose_as_feature"] is False
    assert len(table) == len(members) * len(report.WINDOWS)


def test_missing_hy_oas_writes_nothing(report, tmp_path, capsys):
    prices, _oas, _idx, members = _panel(report, oas_last=4.20, oas_1w=4.00, oas_4w=4.15)
    levels = {series_id: pd.Series(dtype="float64") for series_id in report.OAS_SERIES}
    _table, written = report.run_report(
        prices,
        levels,
        output_path=tmp_path / "credit_confirm_should_not_exist.csv",
        members=members,
    )
    printed = capsys.readouterr().out
    assert written is None
    assert not (tmp_path / "credit_confirm_should_not_exist.csv").exists()
    assert "not proposed as a model feature" in printed
    assert "wrote nothing" in printed or "not written" in printed


def test_fetch_oas_uses_fred_helper_and_skips_a_failure(report, monkeypatch, capsys):
    calls = []

    def fake_levels(series_id, start_date):
        calls.append((series_id, start_date))
        if series_id == "BAMLC0A2CAA":
            raise RuntimeError("series missing")
        return pd.Series([1.25], index=pd.to_datetime(["2016-01-04"]))

    def forbid_reader(*_args, **_kwargs):
        raise AssertionError("DataReader should be reached only inside the FRED helper")

    monkeypatch.setattr("modules.data_ingestion._download_fred_levels", fake_levels)
    monkeypatch.setattr("modules.data_ingestion.web.DataReader", forbid_reader)
    levels = report.fetch_oas_levels(report.FRED_HISTORY_START)
    err = capsys.readouterr().err
    assert calls == [(series_id, report.FRED_HISTORY_START) for series_id in report.OAS_SERIES]
    assert list(levels) == list(report.OAS_SERIES)
    assert levels["BAMLC0A0CM"].iloc[0] == pytest.approx(1.25)
    assert levels["BAMLC0A2CAA"].empty
    assert "BAMLC0A2CAA failed" in err
    assert report.FRED_HISTORY_START < config.BACKTEST_PERIODS["FULL"]["start"]


def test_closes_from_yfinance_frame(report):
    idx = _business_days("2026-11-03", 2)
    raw = pd.DataFrame(
        {
            ("Close", "XLK"): [10.0, 11.0],
            ("Close", "VOO"): [20.0, 21.0],
            ("Open", "XLK"): [9.0, 10.0],
            ("Open", "VOO"): [19.0, 20.0],
        },
        index=idx,
    )
    raw.columns = pd.MultiIndex.from_tuples(raw.columns)
    closes = report.closes_from_download(raw, ["XLK", "VOO"])
    assert list(closes.columns) == ["XLK", "VOO"]
    assert closes.loc[idx[-1], "XLK"] == pytest.approx(11.0)
    assert closes.loc[idx[-1], "VOO"] == pytest.approx(21.0)

    single = pd.DataFrame({"Open": [1.0, 1.0], "Close": [5.0, 6.0]}, index=idx)
    out = report.closes_from_download(single, ["HYG"])
    assert list(out.columns) == ["HYG"]
    assert out.iloc[-1, 0] == pytest.approx(6.0)


def test_main_uses_synthetic_feeds(report, monkeypatch, tmp_path, capsys):
    prices, oas, idx, _members = _panel(report, oas_last=4.20, oas_1w=4.00, oas_4w=4.15)
    long = pd.Series([2.0, 2.4], index=pd.to_datetime(["2015-01-02", "2024-06-28"]))
    short = pd.Series(1.1, index=_business_days("2024-01-02", 20))

    def fake_levels(series_id, start_date):
        assert start_date == "1990-01-01"
        if series_id == "BAMLH0A0HYM2":
            return oas
        if series_id == "BAMLC0A4CBBB":
            return short
        if series_id == "BAMLC0A2CAA":
            raise RuntimeError("no such series")
        return long

    def forbid_reader(*_args, **_kwargs):
        raise AssertionError("live FRED was called")

    def forbid_yahoo(*_args, **_kwargs):
        raise AssertionError("live Yahoo was called")

    monkeypatch.setattr("modules.data_ingestion._download_fred_levels", fake_levels)
    monkeypatch.setattr("modules.data_ingestion.web.DataReader", forbid_reader)
    monkeypatch.setattr(report, "fetch_prices", lambda tickers, start: prices)
    monkeypatch.setattr("yfinance.download", forbid_yahoo, raising=False)
    dest = tmp_path / "credit_confirm.csv"
    code = report.main(["--output", str(dest), "--history-start", "1990-01-01"])
    printed = capsys.readouterr().out
    assert code == 0
    assert dest.exists()
    assert "eligible as a model feature" in printed
    assert "not proposed as a model feature" in printed
    assert report.FLAG in printed
    saved = pd.read_csv(dest)
    hit = saved[(saved["ticker"] == "XLK") & (saved["window"] == "1w")]
    assert len(hit) == 1
    assert hit.iloc[0]["flag"] == "equity up, credit wider"


def test_default_output_path_is_under_data_research(report):
    path = report.output_path_for("2026-11-27")
    assert path.name == "credit_confirm_2026-11-27.csv"
    assert path.parent == report.REPO_ROOT / "data" / "research"


def test_script_is_report_only():
    text = (
        Path(__file__).resolve().parents[1] / "scripts" / "credit_confirm_report.py"
    ).read_text().lower()
    for banned in ("fund_scorer", "portfolio_optimizer", "supabase", "databento"):
        assert banned not in text
