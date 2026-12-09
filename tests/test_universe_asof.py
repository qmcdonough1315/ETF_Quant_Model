"""Point-in-time ETF universe: 12-month seasoning and delist dates."""

from __future__ import annotations

import json

import pandas as pd
import pytest

import config
from modules.backtest_tax import identical_set
from modules.data_ingestion import fetch_etf_returns
from modules.point_in_time import (
    DEFAULT_DELISTED_UNIVERSE,
    DEFAULT_UNIVERSE_HISTORY,
    SURVIVORSHIP_FILE_COMPLETE,
    _DELIST_CACHE,
    _HISTORY_CACHE,
    apply_delist_to_prices,
    apply_delist_to_returns,
    apply_ticker_renames_to_prices,
    backtest_tickers,
    category_for_ticker,
    load_delist_events,
    load_etf_universe_history,
    survivorship_complete,
    universe_asof,
    warn_incomplete_survivorship,
)
from run_walkforward_backtest import _write_period_artifacts, run_walkforward_backtest


def _history() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"ticker": "OLD", "inception_date": "2000-01-31", "delist_date": ""},
            {"ticker": "EXACT", "inception_date": "2019-01-31", "delist_date": ""},
            {"ticker": "LATE", "inception_date": "2019-02-01", "delist_date": ""},
            {"ticker": "DEAD", "inception_date": "2000-01-31", "delist_date": "2019-12-31"},
            {"ticker": "TODAY", "inception_date": "2000-01-31", "delist_date": "2020-01-31"},
            {"ticker": "SOON", "inception_date": "2000-01-31", "delist_date": "2020-02-01"},
            {"ticker": "future", "inception_date": "2021-06-01", "delist_date": ""},
        ]
    )


def test_universe_asof_requires_twelve_months_and_no_delist():
    # As-of 2020-01-31, the 12-month cutoff is 2019-01-31.
    got = universe_asof("2020-01-31", history=_history())
    assert got == ["EXACT", "OLD", "SOON"]


def test_universe_asof_includes_name_the_day_it_seasons():
    # LATE listed 2019-02-01, so it seasons on 2020-02-01 and not the day before.
    assert "LATE" not in universe_asof("2020-01-31", history=_history())
    assert "LATE" in universe_asof("2020-02-01", history=_history())


def test_delist_on_the_asof_date_excludes_the_name():
    names = universe_asof(pd.Timestamp("2020-01-31"), history=_history())
    assert "TODAY" not in names
    assert "DEAD" not in names
    assert "SOON" in names


def test_shipped_history_covers_current_survivors():
    hist = load_etf_universe_history()
    assert list(hist.columns) == ["ticker", "inception_date", "delist_date"]
    missing = sorted(set(config.ETF_POPULATION) - set(hist["ticker"]))
    assert missing == []
    assert hist["inception_date"].notna().all()
    # Survivor rows stay listed. Closed names come from etf_universe_delisted.csv.
    survivors = hist.loc[hist["ticker"].isin(config.ETF_POPULATION)]
    assert survivors["delist_date"].isna().all()
    assert hist["delist_date"].notna().any()
    assert hist["ticker"].is_unique

    asof = pd.Timestamp("2019-01-31")
    eligible = set(universe_asof(asof, history=hist))
    cutoff = (asof - pd.DateOffset(months=12)).normalize()
    too_new = set(hist.loc[hist["inception_date"] > cutoff, "ticker"])
    assert too_new
    assert too_new.isdisjoint(eligible)
    assert "SPY" in eligible
    assert "VOO" in eligible
    # Recent listings must not be eligible at the start of the FULL window.
    assert "OAKM" not in eligible
    assert "AQEC" not in eligible
    oakm = hist.loc[hist["ticker"] == "OAKM", "inception_date"].iloc[0]
    assert oakm >= pd.Timestamp("2024-01-01")


def test_min_listed_months_rejects_negative():
    with pytest.raises(ValueError):
        universe_asof("2020-01-31", history=_history(), min_listed_months=-1)


def test_delist_on_2022_06_30_is_in_through_may_and_out_in_july():
    # Eligible while delist_date is strictly after the decision date.
    history = pd.DataFrame(
        [
            {"ticker": "GONE", "inception_date": "2000-01-31", "delist_date": "2022-06-30"},
            {"ticker": "LIVE", "inception_date": "2000-01-31", "delist_date": ""},
        ]
    )
    assert "GONE" in universe_asof("2022-05-31", history=history)
    assert "GONE" not in universe_asof("2022-07-31", history=history)
    assert "LIVE" in universe_asof("2022-07-31", history=history)


def test_universe_asof_merges_delisted_file(tmp_path, monkeypatch):
    survivors = tmp_path / "etf_universe_history.csv"
    delisted = tmp_path / "etf_universe_delisted.csv"
    survivors.write_text(
        "ticker,inception_date,delist_date\n"
        "LIVE,2000-01-31,\n"
        "BOTH,2000-01-31,\n"
    )
    delisted.write_text(
        "ticker,name,category,inception_date,delist_date,source\n"
        "GONE,Gone Fund,Mid Cap,2000-01-31,2022-06-30,unit-test closure notice\n"
        "BOTH,Both Fund,Mid Cap,2000-01-31,2022-06-30,unit-test closure notice\n"
    )
    monkeypatch.setattr(
        "modules.point_in_time.DEFAULT_UNIVERSE_HISTORY", survivors
    )
    monkeypatch.setattr(
        "modules.point_in_time.DEFAULT_DELISTED_UNIVERSE", delisted
    )
    _HISTORY_CACHE.clear()
    _DELIST_CACHE.clear()

    may = universe_asof("2022-05-31")
    july = universe_asof("2022-07-31")
    assert "GONE" in may
    assert "BOTH" in may
    assert "LIVE" in may
    assert "GONE" not in july
    assert "BOTH" not in july
    assert "LIVE" in july


def test_shipped_delisted_seed_is_merged_and_sourced():
    raw = pd.read_csv(DEFAULT_DELISTED_UNIVERSE)
    assert list(raw.columns) == [
        "ticker",
        "name",
        "category",
        "inception_date",
        "delist_date",
        "source",
    ]
    assert raw["ticker"].is_unique
    assert raw["delist_date"].notna().all()
    assert raw["inception_date"].notna().all()
    assert raw["source"].astype(str).str.strip().ne("").all()
    assert set(raw["ticker"]).isdisjoint(set(config.ETF_POPULATION))

    survivor_file = pd.read_csv(DEFAULT_UNIVERSE_HISTORY)
    assert survivor_file["delist_date"].isna().all()

    events = load_delist_events()
    assert set(raw["ticker"]) == set(events["ticker"])
    assert events["liquidation_value"].isna().all()

    hist = load_etf_universe_history()
    midf = hist.loc[hist["ticker"] == "MIDF"].iloc[0]
    assert midf["inception_date"] == pd.Timestamp("2019-06-06")
    assert midf["delist_date"] == pd.Timestamp("2022-08-22")
    assert "MIDF" not in universe_asof("2020-06-05")
    assert "MIDF" in universe_asof("2020-06-30")
    assert "MIDF" in universe_asof("2022-07-29")
    assert "MIDF" not in universe_asof("2022-08-22")
    assert "MIDF" not in universe_asof("2022-08-31")
    assert category_for_ticker("MIDF") == "Mid Cap"
    assert category_for_ticker("SPY") == "Core Large Cap"
    assert SURVIVORSHIP_FILE_COMPLETE is False
    assert survivorship_complete() is False


def test_survivorship_complete_is_false_without_any_delist_date(monkeypatch):
    monkeypatch.setattr("modules.point_in_time.SURVIVORSHIP_FILE_COMPLETE", True)
    blank = pd.DataFrame(
        {
            "ticker": ["SPY"],
            "inception_date": ["1993-01-29"],
            "delist_date": [""],
        }
    )
    dated = pd.DataFrame(
        {
            "ticker": ["GONE"],
            "inception_date": ["2000-01-31"],
            "delist_date": ["2022-06-30"],
        }
    )
    assert survivorship_complete(blank) is False
    assert survivorship_complete(dated) is True


def test_summary_json_carries_survivorship_flag(tmp_path, monkeypatch):
    monkeypatch.setattr("modules.point_in_time.SURVIVORSHIP_FILE_COMPLETE", True)
    blank = pd.DataFrame(
        {
            "ticker": ["SPY"],
            "inception_date": [pd.Timestamp("1993-01-29")],
            "delist_date": [pd.NaT],
        }
    )
    monkeypatch.setattr(
        "modules.point_in_time.load_etf_universe_history",
        lambda *args, **kwargs: blank.copy(),
    )
    frame = pd.DataFrame({"Status": ["ok"]})
    _write_period_artifacts(tmp_path, "COVID", frame)
    summary = json.loads((tmp_path / "COVID" / "summary.json").read_text())
    assert summary["survivorship_complete"] is False

    dated = pd.DataFrame(
        {
            "ticker": ["GONE"],
            "inception_date": [pd.Timestamp("2000-01-31")],
            "delist_date": [pd.Timestamp("2022-06-30")],
        }
    )
    monkeypatch.setattr(
        "modules.point_in_time.load_etf_universe_history",
        lambda *args, **kwargs: dated.copy(),
    )
    _write_period_artifacts(tmp_path, "FULL", frame)
    complete = json.loads((tmp_path / "FULL" / "summary.json").read_text())
    assert complete["survivorship_complete"] is True


def test_backtest_warns_when_no_delist_date_is_present(tmp_path, monkeypatch, capsys):
    blank = pd.DataFrame(
        {
            "ticker": ["AAA"],
            "inception_date": [pd.Timestamp("2000-01-31")],
            "delist_date": [pd.NaT],
        }
    )
    monkeypatch.setattr("modules.point_in_time.SURVIVORSHIP_FILE_COMPLETE", True)
    monkeypatch.setattr(
        "modules.point_in_time.load_etf_universe_history",
        lambda *args, **kwargs: blank.copy(),
    )
    dates = pd.to_datetime(["2020-01-31", "2020-02-29", "2020-03-31", "2020-04-30"])
    prices = pd.DataFrame(
        {
            "AAA": [0.0, 0.10, 0.02, 0.01],
            "VOO": [0.0, 0.01, 0.01, 0.01],
            "JEPI": [0.0, 0.01, 0.01, 0.01],
            "VGT": [0.0, 0.01, 0.01, 0.01],
        },
        index=dates,
    )
    factors = pd.DataFrame({"Mkt-RF": [0.01, 0.01, 0.01, 0.01]}, index=dates)
    macro = pd.DataFrame({"vix": [15.0, 16.0, 17.0, 18.0]}, index=dates)
    monkeypatch.setattr(
        "run_walkforward_backtest.fetch_all_data",
        lambda *_a, **_k: (prices, factors, macro),
    )
    monkeypatch.setattr(
        "run_walkforward_backtest.fetch_macro_vintages",
        lambda *_a, **_k: pd.DataFrame(),
    )
    monkeypatch.setattr("run_walkforward_backtest.universe_asof", lambda *_a, **_k: ["AAA"])
    monkeypatch.setattr(
        "run_walkforward_backtest.run_kalman_filter_regressions", lambda *_a, **_k: {}
    )
    monkeypatch.setattr(
        "run_walkforward_backtest.generate_factor_forecasts", lambda *_a, **_k: {}
    )
    monkeypatch.setattr(
        "run_walkforward_backtest.score_and_rank_funds",
        lambda *_a, **_k: (
            pd.DataFrame({"Ticker": ["AAA"], "Target_Weight": [1.0]}),
            pd.DataFrame(),
            pd.DataFrame(),
        ),
    )

    results = run_walkforward_backtest(
        start_date="2020-01-31",
        end_date="2020-04-30",
        initial_capital=10_000.0,
        rebalance_step_months=1,
        risk_free_rate=0.0,
        cost_bps_one_way=0.0,
        period_id="COVID",
        universe=["AAA"],
        artifact_dir=tmp_path,
        fail_on_error=False,
        exit_rule="calendar_3m",
    )
    message = capsys.readouterr().out
    assert "WARNING: survivorship_complete=False" in message
    assert "No delist_date" in message
    assert results.attrs["survivorship_complete"] is False
    summary = json.loads((tmp_path / "COVID" / "summary.json").read_text())
    assert summary["survivorship_complete"] is False


def test_partial_seed_warns_that_survivorship_is_incomplete(capsys):
    assert warn_incomplete_survivorship() is True
    message = capsys.readouterr().out
    assert "WARNING: survivorship_complete=False" in message
    assert "partial seed" in message


def test_returns_end_at_delist_month_and_use_liquidation_value():
    prices = pd.DataFrame(
        {"DEAD": [100.0, 110.0, 90.0, 80.0]},
        index=pd.to_datetime(["2022-04-30", "2022-05-31", "2022-06-30", "2022-07-31"]),
    )
    events = pd.DataFrame(
        {
            "ticker": ["DEAD"],
            "delist_date": ["2022-06-30"],
            "liquidation_value": [50.0],
        }
    )
    clipped = apply_delist_to_prices(prices, events)
    assert clipped.loc[pd.Timestamp("2022-06-30"), "DEAD"] == pytest.approx(50.0)
    assert pd.isna(clipped.loc[pd.Timestamp("2022-07-31"), "DEAD"])
    june_return = clipped["DEAD"].pct_change().loc[pd.Timestamp("2022-06-30")]
    assert june_return == pytest.approx(50.0 / 110.0 - 1.0)

    kept = apply_delist_to_prices(
        prices,
        pd.DataFrame({"ticker": ["DEAD"], "delist_date": ["2022-06-30"]}),
    )
    assert kept.loc[pd.Timestamp("2022-06-30"), "DEAD"] == pytest.approx(90.0)
    assert pd.isna(kept.loc[pd.Timestamp("2022-07-31"), "DEAD"])

    returns = pd.DataFrame(
        {"DEAD": [0.01, 0.02, -0.03, 0.04], "LIVE": [0.01, 0.01, 0.01, 0.01]},
        index=pd.to_datetime(["2022-04-30", "2022-05-31", "2022-06-30", "2022-07-31"]),
    )
    ended = apply_delist_to_returns(returns, events)
    assert ended.loc[pd.Timestamp("2022-06-30"), "DEAD"] == pytest.approx(-0.03)
    assert pd.isna(ended.loc[pd.Timestamp("2022-07-31"), "DEAD"])
    assert ended.loc[pd.Timestamp("2022-07-31"), "LIVE"] == pytest.approx(0.01)


def test_rhs_not_in_live_universe_but_joined_history_resolves():
    """RHS→RSPS rename: live book is RSPS; PIT before 2023-06-07 still sees RHS."""
    assert "RHS" not in config.ETF_POPULATION
    assert "RSPS" in config.ETF_POPULATION
    assert "RHS" not in config.ETF_CATEGORY_BY_TICKER
    assert config.ETF_CATEGORY_BY_TICKER["RSPS"] == "Consumer Staples"
    assert category_for_ticker("RSPS") == "Consumer Staples"
    assert category_for_ticker("RHS") == "Consumer Staples"
    # Wash-sale helper still resolves for both symbols (category peers / identity).
    assert "RSPS" in identical_set("RSPS")
    assert "RHS" in identical_set("RHS")

    hist = load_etf_universe_history()
    rsps = hist.loc[hist["ticker"] == "RSPS"].iloc[0]
    assert rsps["inception_date"] == pd.Timestamp("2006-11-07")
    assert pd.isna(rsps["delist_date"])
    raw = pd.read_csv(DEFAULT_UNIVERSE_HISTORY)
    note = str(raw.loc[raw["ticker"].str.upper() == "RSPS", "note"].iloc[0])
    assert "renamed from RHS 2023-06" in note

    assert "RHS" in universe_asof("2020-01-31")
    assert "RSPS" not in universe_asof("2020-01-31")
    assert "RHS" in universe_asof("2023-06-06")
    assert "RSPS" not in universe_asof("2023-06-06")
    assert "RSPS" in universe_asof("2023-06-07")
    assert "RHS" not in universe_asof("2023-06-07")
    assert "RHS" in backtest_tickers()
    assert "RSPS" in backtest_tickers()


def test_apply_ticker_renames_splits_closes_at_rename_month():
    idx = pd.to_datetime(["2023-04-01", "2023-05-01", "2023-06-01", "2023-07-01"])
    # Yahoo-style successor series that still carries pre-rename history.
    prices = pd.DataFrame({"RSPS": [10.0, 11.0, 12.0, 13.0]}, index=idx)
    stitched = apply_ticker_renames_to_prices(prices)
    assert stitched.loc[pd.Timestamp("2023-04-01"), "RHS"] == pytest.approx(10.0)
    assert stitched.loc[pd.Timestamp("2023-05-01"), "RHS"] == pytest.approx(11.0)
    assert pd.isna(stitched.loc[pd.Timestamp("2023-06-01"), "RHS"])
    assert pd.isna(stitched.loc[pd.Timestamp("2023-04-01"), "RSPS"])
    assert stitched.loc[pd.Timestamp("2023-06-01"), "RSPS"] == pytest.approx(12.0)
    assert stitched.loc[pd.Timestamp("2023-07-01"), "RSPS"] == pytest.approx(13.0)


def test_fetch_etf_returns_stops_at_delist_and_uses_liquidation(monkeypatch):
    idx = pd.to_datetime(["2022-05-01", "2022-06-01", "2022-07-01"])
    close = pd.DataFrame({"DEAD": [100.0, 110.0, 120.0]}, index=idx)
    monkeypatch.setattr(
        "modules.data_ingestion.yf.download",
        lambda *args, **kwargs: pd.concat({"Close": close}, axis=1),
    )
    monkeypatch.setattr(
        "modules.data_ingestion.live_decision_asof",
        lambda today=None: pd.Period("2026-11", freq="M"),
    )
    events = pd.DataFrame(
        {
            "ticker": ["DEAD"],
            "delist_date": ["2022-06-30"],
            "liquidation_value": [55.0],
        }
    )
    monkeypatch.setattr(
        "modules.point_in_time.load_delist_events",
        lambda *args, **kwargs: events,
    )
    returns = fetch_etf_returns(["DEAD"])
    june = pd.Period("2022-06", freq="M")
    assert june in returns.index
    assert pd.Period("2022-07", freq="M") not in returns.index
    assert float(returns.loc[june, "DEAD"]) == pytest.approx(55.0 / 100.0 - 1.0)
