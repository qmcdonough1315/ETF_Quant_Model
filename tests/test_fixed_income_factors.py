"""TERM/DEF construction and the fixed-income factor switch (default off)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import config
from modules.data_ingestion import (
    _reject_universe_series,
    assemble_bond_factors,
    def_return_from_baa_minus_dgs10,
    fetch_bond_factors,
    treasury_return_from_yield,
)
from modules.dynamic_beta_estimator import (
    factors_for_ticker,
    run_kalman_filter_regressions,
    state_columns_for_factors,
)
from modules.factor_forecaster import generate_factor_forecasts
from modules.fund_scorer import _factor_set, score_and_rank_funds
from modules.point_in_time import ken_french_asof
from run_walkforward_backtest import _write_period_artifacts


BOND = "BOND_DUMMY"
ALT = "ALT_DUMMY"
EQUITY = "EQ_DUMMY"


def _month_end(start: str, periods: int) -> pd.DatetimeIndex:
    return pd.date_range(start, periods=periods, freq="ME")


def test_fixed_income_factors_default_off():
    assert config.FIXED_INCOME_FACTORS is False
    assert config.BOND_FACTORS == ["Mkt_RF", "TERM", "DEF"]
    assert factors_for_ticker("BND") == list(config.TARGET_FACTORS)
    assert factors_for_ticker("GLD") == list(config.TARGET_FACTORS)


def test_def_yield_proxy_flag_default_off():
    """Walk-forward DEF proxy hook stays off; live DEF is not swapped."""
    assert config.USE_DEF_YIELD_PROXY is False
    assert config.BOND_DEF_BAA_SERIES == "DBAA"
    assert config.DEF_PROXY_DURATION == 8.0


# Sharpe from the checked-in HOLD_OUT pair. A later regen must keep these
# numbers and the non-compliance label, or this test fails.
_HOLD_OUT_CARD = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "research_card"
    / "fixed_income_factors_holdout"
    / "summary.json"
)
_OFF_SHARPE = 1.8897708826847803
_ON_SHARPE = 1.868705485573582


def test_checked_in_holdout_card_is_labeled_noncompliant():
    payload = json.loads(_HOLD_OUT_CARD.read_text(encoding="utf-8"))
    assert payload["compliant"] is False
    assert payload["noncompliant_reasons"] == [
        "revised_macro_fallback",
        "survivorship_incomplete",
    ]
    note = payload["compliance_note"]
    assert "--allow-revised-macro" in note
    assert "CPIAUCSL" in note and "M2SL" in note and "INDPRO" in note
    assert "survivorship_complete" in note
    assert "FIXED_INCOME_FACTORS" in note
    assert "headline HOLD_OUT" in note
    assert payload["allow_revised_macro"] is True
    for side in ("off", "on"):
        assert payload[side]["macro_vintage_source"] == "revised_fallback"
        assert payload[side]["survivorship_complete"] is False
    assert payload["off"]["etf"]["sharpe"] == _OFF_SHARPE
    assert payload["on"]["etf"]["sharpe"] == _ON_SHARPE
    assert payload["comparison"]["sharpe"]["off"] == _OFF_SHARPE
    assert payload["comparison"]["sharpe"]["on"] == _ON_SHARPE
    assert config.FIXED_INCOME_FACTORS is False


def test_bond_series_are_not_universe_etfs():
    ids = [
        config.BOND_CORPORATE_TR_SERIES,
        config.BOND_TERM_YIELD_SERIES,
        config.BOND_RF_SERIES,
        config.BOND_DEF_BAA_SERIES,
    ]
    universe = set(config.ETF_POPULATION)
    for series_id in ids:
        assert series_id not in universe
    with pytest.raises(ValueError, match="ETF_POPULATION"):
        _reject_universe_series(["TLT"])


def test_duration_approximation_and_credit_spread():
    """TERM = carry - duration * dy - RF. DEF = corporate return - Treasury return."""
    stamps = _month_end("1995-12-01", 3)
    # 4.00% then 4.10%: dy = 0.001, carry = 0.04/12, duration 8.
    yields = pd.Series([4.0, 4.0, 4.1], index=stamps)
    got = treasury_return_from_yield(yields, duration=8.0)
    expected_tsy = (0.04 / 12.0) - 8.0 * 0.001
    assert got.iloc[-1] == pytest.approx(expected_tsy)

    corp = pd.Series([100.0, 101.0, 103.0], index=stamps)
    rf = pd.Series([0.002, 0.002, 0.002], index=pd.PeriodIndex(stamps, freq="M"))
    frame = assemble_bond_factors(
        corp_levels=corp,
        yield_levels=yields,
        rf=rf,
        duration=8.0,
        start_date="1990-01-01",
        today="2020-01-15",
    )
    last = frame.index.max()
    assert frame.attrs["term_source"] == "dgs10_duration"
    assert frame.attrs["def_source"] == "ice_bofa_corp_minus_treasury"
    assert "DEF_PROXY" not in frame.columns
    assert frame.loc[last, "TERM"] == pytest.approx(expected_tsy - 0.002)
    corp_ret = 103.0 / 101.0 - 1.0
    assert frame.loc[last, "DEF"] == pytest.approx(corp_ret - expected_tsy)


def test_baa_minus_dgs10_proxy_formula():
    """DEF_PROXY = -duration * Δ(DBAA − DGS10) with yields in decimal."""
    stamps = _month_end("1995-12-01", 3)
    # Spread 2.00% → 2.20%: Δspread = 0.002, duration 8 → proxy = -0.016.
    baa = pd.Series([6.0, 6.0, 6.3], index=stamps)
    dgs = pd.Series([4.0, 4.0, 4.1], index=stamps)
    got = def_return_from_baa_minus_dgs10(baa, dgs, duration=8.0)
    assert got.iloc[-1] == pytest.approx(-8.0 * 0.002)


def test_def_proxy_flag_off_keeps_ice_only():
    stamps = _month_end("1995-12-01", 4)
    corp = pd.Series([100.0, 101.0, 102.0, 104.0], index=stamps)
    yields = pd.Series([4.0, 4.0, 4.05, 4.1], index=stamps)
    baa = pd.Series([6.0, 6.0, 6.1, 6.3], index=stamps)
    rf = pd.Series(0.002, index=pd.PeriodIndex(stamps, freq="M"))
    frame = assemble_bond_factors(
        corp_levels=corp,
        yield_levels=yields,
        rf=rf,
        baa_levels=baa,
        use_def_proxy=False,
        start_date="1990-01-01",
        today="2020-01-15",
    )
    assert "DEF_PROXY" not in frame.columns
    assert frame.attrs["def_source"] == "ice_bofa_corp_minus_treasury"
    assert (frame["def_source"] == "ice_bofa_corp_minus_treasury").all()


def test_def_proxy_flag_on_builds_labeled_alternate():
    stamps = _month_end("1995-12-01", 4)
    corp = pd.Series([100.0, 101.0, 102.0, 104.0], index=stamps)
    yields = pd.Series([4.0, 4.0, 4.05, 4.1], index=stamps)
    baa = pd.Series([6.0, 6.0, 6.1, 6.3], index=stamps)
    rf = pd.Series(0.002, index=pd.PeriodIndex(stamps, freq="M"))
    frame = assemble_bond_factors(
        corp_levels=corp,
        yield_levels=yields,
        rf=rf,
        baa_levels=baa,
        use_def_proxy=True,
        def_proxy_duration=8.0,
        start_date="1990-01-01",
        today="2020-01-15",
    )
    assert "DEF_PROXY" in frame.columns
    assert frame.attrs["def_source"] == "baa_minus_dgs10_duration"
    assert (frame["def_source"] == "baa_minus_dgs10_duration").all()
    # Live DEF stays the ICE corporate − Treasury spread (not the proxy).
    last = frame.index.max()
    # Last month: BAA 6.3→6.1 was prior; Δ(DBAA−DGS10) = (6.3−4.1) − (6.1−4.05) = 0.15 pp → 0.0015
    assert frame.loc[last, "DEF_PROXY"] == pytest.approx(-8.0 * 0.0015)
    assert frame.loc[last, "DEF"] != pytest.approx(frame.loc[last, "DEF_PROXY"])
    assert frame.attrs["ice_def_source"] == "ice_bofa_corp_minus_treasury"


def test_long_treasury_index_is_preferred_over_the_yield_approximation():
    stamps = _month_end("1995-12-01", 3)
    treasury = pd.Series([100.0, 100.0, 110.0], index=stamps)
    corp = pd.Series([100.0, 100.0, 112.0], index=stamps)
    # A flat 4% yield would not produce a 10% Treasury return.
    yields = pd.Series([4.0, 4.0, 4.0], index=stamps)
    rf = pd.Series(0.001, index=pd.PeriodIndex(stamps, freq="M"))
    frame = assemble_bond_factors(
        corp_levels=corp,
        yield_levels=yields,
        rf=rf,
        treasury_levels=treasury,
        treasury_series_id="ICE_TSY_TR",
        start_date="1996-01-01",
        today="2020-01-15",
    )
    last = frame.index.max()
    assert frame.attrs["term_source"] == "ice_bofa_treasury_tr"
    assert frame.loc[last, "treasury_return"] == pytest.approx(0.10)
    assert frame.loc[last, "TERM"] == pytest.approx(0.10 - 0.001)
    assert frame.loc[last, "DEF"] == pytest.approx((1.12 / 1.00 - 1.0) - 0.10)


def test_short_treasury_index_falls_back_to_duration():
    stamps = _month_end("2023-11-01", 4)
    treasury = pd.Series([100.0, 101.0, 102.0, 103.0], index=stamps)
    corp = treasury * 1.01
    yields = pd.Series(4.0, index=_month_end("1995-12-01", 4))
    # The short index does not cover 1996, so the helper must not be asked to
    # prefer it. fetch_bond_factors drops it before assemble; this checks the
    # coverage rule the fetch uses.
    from modules.data_ingestion import _covers_start

    assert _covers_start(treasury, "1996-01-01") is False
    assert _covers_start(yields, "1996-01-01") is True
    rf = pd.Series(0.002, index=pd.PeriodIndex(yields.index, freq="M"))
    frame = assemble_bond_factors(
        corp_levels=corp,
        yield_levels=yields,
        rf=rf,
        treasury_levels=None,
        start_date="1996-01-01",
        today="2020-01-15",
    )
    assert frame.attrs["term_source"] == "dgs10_duration"
    assert frame.index.min() <= pd.Period("1996-02", freq="M")


def test_unfinished_month_is_dropped_like_other_monthly_bars():
    levels = pd.Series([100.0, 101.0, 102.0, 103.0], index=_month_end("2026-08-01", 4))
    yields = pd.Series(4.0, index=levels.index)
    rf = pd.Series(0.002, index=pd.PeriodIndex(levels.index, freq="M"))
    frame = assemble_bond_factors(
        corp_levels=levels,
        yield_levels=yields,
        rf=rf,
        start_date="2026-01-01",
        today="2026-11-15",
    )
    assert pd.Period("2026-11", freq="M") not in frame.index
    assert frame.index.max() == pd.Period("2026-10", freq="M")
    # Same decision-month cutoff as Ken French once the columns share the frame.
    merged = frame[["TERM", "DEF"]].copy()
    merged["Mkt_RF"] = 0.01
    pit = ken_french_asof(merged, pd.Period("2026-10", freq="M"), lag_months=1)
    assert pit.index.max() == pd.Period("2026-09", freq="M")
    assert "TERM" in pit.columns and "DEF" in pit.columns


def test_fetch_bond_factors_prints_corporate_history_and_uses_dgs10(monkeypatch, tmp_path, capsys):
    corp_idx = _month_end("2023-12-01", 36)
    corp = pd.Series(np.linspace(100.0, 136.0, len(corp_idx)), index=corp_idx)
    yield_idx = _month_end("1995-12-01", 40)
    yields = pd.Series(4.0, index=yield_idx)
    fred = {
        "BAMLCC0A0CMTRIV": corp,
        "DGS10": yields,
    }

    def _reader(series_id, source, start=None):
        assert source == "fred"
        assert series_id not in config.ETF_POPULATION
        frame = fred[series_id].to_frame(series_id)
        return frame

    monkeypatch.setattr("modules.data_ingestion.web.DataReader", _reader)
    monkeypatch.setattr(
        "modules.data_ingestion.BOND_FACTORS_CACHE_PATH",
        str(tmp_path / "bond_factors.csv"),
    )
    monkeypatch.setattr(config, "BOND_TREASURY_TR_SERIES", None)
    monkeypatch.setattr(config, "USE_DEF_YIELD_PROXY", False)
    rf_idx = pd.period_range("1995-12", periods=40, freq="M")
    rf = pd.Series(0.002, index=rf_idx)
    frame = fetch_bond_factors("1996-01-01", rf=rf, today="1999-06-15")
    printed = capsys.readouterr().out
    assert "BAMLCC0A0CMTRIV" in printed
    assert "years" in printed
    assert "DGS10" in printed
    assert "dgs10_duration" in printed
    assert "USE_DEF_YIELD_PROXY is off" in printed
    assert "DBAA" not in printed
    assert frame.attrs["term_source"] == "dgs10_duration"
    assert frame.attrs["def_source"] == "ice_bofa_corp_minus_treasury"
    assert "TERM" in frame.columns and "DEF" in frame.columns
    assert "DEF_PROXY" not in frame.columns
    # Corporate history starts in 2023, so DEF is empty on a 1996-1999 yield sample
    # that ends before the corporate index. TERM still exists from DGS10.
    assert frame["TERM"].notna().any()
    cache = pd.read_csv(tmp_path / "bond_factors.csv")
    assert "def_source" in cache.columns
    assert "DEF_PROXY" not in cache.columns
    assert (cache["def_source"] == "ice_bofa_corp_minus_treasury").all()


def test_fetch_bond_factors_proxy_on_builds_def_proxy(monkeypatch, tmp_path, capsys):
    corp_idx = _month_end("2023-12-01", 24)
    corp = pd.Series(np.linspace(100.0, 124.0, len(corp_idx)), index=corp_idx)
    yield_idx = _month_end("1995-12-01", 48)
    yields = pd.Series(np.linspace(4.0, 4.5, len(yield_idx)), index=yield_idx)
    baa = pd.Series(np.linspace(6.0, 6.8, len(yield_idx)), index=yield_idx)
    fred = {
        "BAMLCC0A0CMTRIV": corp,
        "DGS10": yields,
        "DBAA": baa,
    }

    def _reader(series_id, source, start=None):
        assert source == "fred"
        assert series_id not in config.ETF_POPULATION
        return fred[series_id].to_frame(series_id)

    monkeypatch.setattr("modules.data_ingestion.web.DataReader", _reader)
    monkeypatch.setattr(
        "modules.data_ingestion.BOND_FACTORS_CACHE_PATH",
        str(tmp_path / "bond_factors.csv"),
    )
    monkeypatch.setattr(config, "BOND_TREASURY_TR_SERIES", None)
    monkeypatch.setattr(config, "USE_DEF_YIELD_PROXY", True)
    rf_idx = pd.period_range("1995-12", periods=48, freq="M")
    rf = pd.Series(0.002, index=rf_idx)
    frame = fetch_bond_factors("1996-01-01", rf=rf, today="1999-06-15")
    printed = capsys.readouterr().out
    assert "DBAA" in printed
    assert "DEF_PROXY" in printed
    assert "years" in printed
    assert frame.attrs["def_source"] == "baa_minus_dgs10_duration"
    assert "DEF_PROXY" in frame.columns
    assert frame["DEF_PROXY"].notna().any()
    # Live DEF column remains the ICE spread (short corp history → mostly NaN here).
    assert "DEF" in frame.columns
    cache = pd.read_csv(tmp_path / "bond_factors.csv")
    assert "DEF_PROXY" in cache.columns
    assert (cache["def_source"] == "baa_minus_dgs10_duration").all()


def _panel(n_months: int = 36, seed: int = 11):
    rng = np.random.default_rng(seed)
    idx = pd.period_range("2018-01", periods=n_months, freq="M")
    mkt = rng.normal(0.01, 0.04, size=n_months)
    term = rng.normal(0.002, 0.015, size=n_months)
    default = rng.normal(0.001, 0.01, size=n_months)
    factors = {name: rng.normal(0.0, 0.02, size=n_months) for name in config.TARGET_FACTORS}
    factors["Mkt_RF"] = mkt
    factors["TERM"] = term
    factors["DEF"] = default
    rf = np.full(n_months, 0.002)
    bond_excess = 0.15 * mkt + 0.9 * term + 0.55 * default
    alt_excess = 0.4 * mkt + rng.normal(0.0, 0.01, size=n_months)
    eq_excess = 1.0 * mkt + 0.2 * factors["SMB"]
    etf = pd.DataFrame(
        {
            BOND: bond_excess + rf,
            ALT: alt_excess + rf,
            EQUITY: eq_excess + rf,
        },
        index=idx,
    )
    factor_df = pd.DataFrame(factors, index=idx)
    factor_df["RF"] = rf
    return etf, factor_df


def _install_categories(monkeypatch):
    monkeypatch.setitem(config.ETF_CATEGORY_BY_TICKER, BOND, "Fixed Income & Credit")
    monkeypatch.setitem(
        config.ETF_CATEGORY_BY_TICKER, ALT, "Alts / Commodities / Managed Futures"
    )
    monkeypatch.setitem(config.ETF_CATEGORY_BY_TICKER, EQUITY, "Core Large Cap")


def _predictions():
    preds = {name: 0.01 + 0.002 * i for i, name in enumerate(config.TARGET_FACTORS)}
    preds["TERM"] = 0.008
    preds["DEF"] = 0.012
    return preds


def _expected_from_states(states: pd.DataFrame, factors: list[str], preds: dict) -> float:
    recent = (
        states.tail(config.FUND_SCORE_EWM_TAIL_MONTHS)
        .ewm(span=config.FUND_SCORE_EWM_SPAN)
        .mean()
        .iloc[-1]
    )
    beta = np.array([float(recent[config.FACTOR_STATE_COLUMNS[f]]) for f in factors])
    tilted = np.array([preds[f] * config.FACTOR_TILTS[f] for f in factors])
    return float(np.dot(beta, tilted))


def _score(etf, profiles, preds):
    _top, _betas, scores = score_and_rank_funds(
        profiles,
        {"predictions": preds},
        prices=etf,
    )
    return scores.set_index("Ticker")


def test_switch_on_scores_bond_ticker_on_term_def_and_leaves_alts(monkeypatch):
    _install_categories(monkeypatch)
    monkeypatch.setattr(config, "FIXED_INCOME_FACTORS", True)
    etf, factors = _panel(36)
    assert factors_for_ticker(BOND) == ["Mkt_RF", "TERM", "DEF"]
    assert factors_for_ticker(ALT) == list(config.TARGET_FACTORS)
    assert factors_for_ticker(EQUITY) == list(config.TARGET_FACTORS)

    profiles = run_kalman_filter_regressions(etf, factors)
    bond_cols = state_columns_for_factors(config.BOND_FACTORS)
    equity_cols = state_columns_for_factors(config.TARGET_FACTORS)
    assert list(profiles[BOND].columns) == bond_cols
    assert list(profiles[ALT].columns) == equity_cols
    assert list(profiles[EQUITY].columns) == equity_cols
    assert _factor_set(profiles[BOND]) == list(config.BOND_FACTORS)
    assert profiles.diagnostics["per_ticker"][BOND]["factor_set"] == "bond"
    assert profiles.diagnostics["per_ticker"][ALT]["factor_set"] == "equity"

    preds = _predictions()
    scores = _score(etf, profiles, preds)
    assert scores.loc[BOND, "Factor_Set"] == "bond"
    assert scores.loc[ALT, "Factor_Set"] == "equity"
    assert scores.loc[BOND, "Expected_Factor_Return_3M"] == pytest.approx(
        _expected_from_states(profiles[BOND], config.BOND_FACTORS, preds)
    )
    assert scores.loc[EQUITY, "Expected_Factor_Return_3M"] == pytest.approx(
        _expected_from_states(profiles[EQUITY], config.TARGET_FACTORS, preds)
    )
    # Equity-only betas were not estimated, so they do not create an RMW drag.
    assert scores.loc[BOND, "Beta_RMW"] == pytest.approx(0.0)
    assert scores.loc[BOND, "Beta_TERM"] != pytest.approx(0.0)


def test_switch_off_scores_bond_ticker_on_equity_factors(monkeypatch):
    _install_categories(monkeypatch)
    monkeypatch.setattr(config, "FIXED_INCOME_FACTORS", False)
    etf, factors = _panel(36)
    profiles = run_kalman_filter_regressions(etf, factors)
    equity_cols = state_columns_for_factors(config.TARGET_FACTORS)
    assert list(profiles[BOND].columns) == equity_cols
    assert "beta_term" not in profiles[BOND].columns
    assert profiles.diagnostics["per_ticker"][BOND]["factor_set"] == "equity"

    preds = _predictions()
    scores = _score(etf, profiles, preds)
    assert "Beta_TERM" not in scores.columns
    assert "Factor_Set" not in scores.columns
    assert scores.loc[BOND, "Expected_Factor_Return_3M"] == pytest.approx(
        _expected_from_states(profiles[BOND], config.TARGET_FACTORS, preds)
    )


def test_switch_changes_the_bond_expected_return(monkeypatch):
    _install_categories(monkeypatch)
    etf, factors = _panel(36)
    preds = _predictions()

    monkeypatch.setattr(config, "FIXED_INCOME_FACTORS", False)
    off = _score(etf, run_kalman_filter_regressions(etf, factors), preds)
    monkeypatch.setattr(config, "FIXED_INCOME_FACTORS", True)
    on = _score(etf, run_kalman_filter_regressions(etf, factors), preds)
    assert on.loc[BOND, "Expected_Factor_Return_3M"] != pytest.approx(
        off.loc[BOND, "Expected_Factor_Return_3M"]
    )
    # Alternatives are not moved onto TERM/DEF.
    assert list(
        run_kalman_filter_regressions(etf[[ALT]], factors)[ALT].columns
    ) == state_columns_for_factors(config.TARGET_FACTORS)


def test_short_bond_history_stays_on_equity_factors(monkeypatch):
    _install_categories(monkeypatch)
    monkeypatch.setattr(config, "FIXED_INCOME_FACTORS", True)
    etf, factors = _panel(n_months=36)
    # DEF only exists for the last 10 months, under the 24-month seed.
    # Equity factors still cover the full sample, so the name is not dropped.
    factors.loc[factors.index[:-10], "DEF"] = np.nan
    profiles = run_kalman_filter_regressions(etf, factors)
    assert BOND in profiles
    assert list(profiles[BOND].columns) == state_columns_for_factors(config.TARGET_FACTORS)
    assert profiles.diagnostics["per_ticker"][BOND]["factor_set"] == "equity"


def test_equity_forecasts_unchanged_when_bond_factors_are_added(monkeypatch):
    idx = pd.period_range("2016-01", periods=72, freq="M")
    rng = np.random.default_rng(3)
    factors = pd.DataFrame(
        {col: rng.normal(0.0, 0.02, size=len(idx)) for col in config.TARGET_FACTORS},
        index=idx,
    )
    factors["RF"] = 0.002
    factors["TERM"] = rng.normal(0.001, 0.01, size=len(idx))
    factors["DEF"] = rng.normal(0.001, 0.008, size=len(idx))
    macro_cols = [
        "cpi_inflation",
        "yield_curve_slope",
        "wti_oil",
        "usd_index",
        "vix",
        "credit_spread",
        "money_supply_m2",
        "industrial_prod",
    ]
    macro = pd.DataFrame(
        {col: rng.normal(0.0, 0.01, size=len(idx)) for col in macro_cols},
        index=idx,
    )
    monkeypatch.setattr(config, "FIXED_INCOME_FACTORS", False)
    off = generate_factor_forecasts(factors, macro)["predictions"]
    monkeypatch.setattr(config, "FIXED_INCOME_FACTORS", True)
    on = generate_factor_forecasts(factors, macro)["predictions"]
    assert set(config.TARGET_FACTORS).issubset(off)
    assert "TERM" not in off and "DEF" not in off
    assert "TERM" in on and "DEF" in on
    for factor in config.TARGET_FACTORS:
        assert on[factor] == pytest.approx(off[factor], rel=1e-10, abs=1e-12)


def test_summary_records_the_switch(tmp_path, monkeypatch):
    frame = pd.DataFrame({"Rebalance_Date": ["2024-07"]})
    frame.attrs["start_date"] = "2024-07-31"
    frame.attrs["end_date"] = None
    frame.attrs["strategy_summary"] = {"sharpe": 0.2}
    frame.attrs["benchmark_summaries"] = {}
    monkeypatch.setattr(config, "FIXED_INCOME_FACTORS", False)
    _write_period_artifacts(tmp_path, "HOLD_OUT", frame)
    off = json.loads((tmp_path / "HOLD_OUT" / "summary.json").read_text())
    assert off["fixed_income_factors"] is False

    monkeypatch.setattr(config, "FIXED_INCOME_FACTORS", True)
    _write_period_artifacts(tmp_path / "on", "HOLD_OUT", frame)
    on = json.loads((tmp_path / "on" / "HOLD_OUT" / "summary.json").read_text())
    assert on["fixed_income_factors"] is True
