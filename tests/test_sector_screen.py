"""Weekly sector screen. Synthetic frames and committed fixtures; no network."""

from __future__ import annotations

import importlib.util
import shutil
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from sector_screen import loaders, render, screen, universe

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "sector_screen"
ET = ZoneInfo("America/New_York")
ASOF = pd.Timestamp("2026-12-04")


def _load_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_sector_screen.py"
    spec = importlib.util.spec_from_file_location("run_sector_screen_under_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def script():
    return _load_script()


def _no_network(*_args, **_kwargs):
    raise AssertionError("network call in a test")


def _flat_panel(end: str = "2026-12-04", periods: int = 100) -> pd.DataFrame:
    idx = pd.bdate_range(end=end, periods=periods)
    return pd.DataFrame({t: 100.0 for t in universe.price_tickers()}, index=idx)


def _set_path(panel: pd.DataFrame, ticker: str, points: dict[int, float]) -> None:
    """Set closes by weeks-before-end; linear in between, flat before the first."""
    end = panel.index[-1]
    weeks = sorted(points, reverse=True)
    days = (panel.index - end).days.to_numpy(dtype="float64")
    xs = [-7.0 * w for w in weeks]
    ys = [points[w] for w in weeks]
    panel[ticker] = np.interp(days, xs, ys)


# ---------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        (datetime(2026, 12, 11, 11, 33, tzinfo=ET), "2026-12-04"),  # Friday before close
        (datetime(2026, 12, 11, 18, 5, tzinfo=ET), "2026-12-11"),  # Friday after settle
        (datetime(2026, 12, 12, 9, 0, tzinfo=ET), "2026-12-11"),  # Saturday
        (datetime(2026, 12, 10, 20, 0, tzinfo=ET), "2026-12-04"),  # Thursday
        # 00:30 UTC Saturday is still Friday evening in New York.
        (datetime(2026, 12, 12, 0, 30, tzinfo=ZoneInfo("UTC")), "2026-12-11"),
    ],
)
def test_most_recent_completed_friday(now, expected):
    assert screen.most_recent_completed_friday(now) == pd.Timestamp(expected)


def test_parse_asof_rejects_unsettled_and_bad_dates(script):
    now = datetime(2026, 12, 11, 11, 33, tzinfo=ET)
    assert script.parse_asof(None, now) == pd.Timestamp("2026-12-04")
    assert script.parse_asof("2026-11-27", now) == pd.Timestamp("2026-11-27")
    with pytest.raises(Exception, match="has not closed"):
        script.parse_asof("2026-12-11", now)
    with pytest.raises(Exception):
        script.parse_asof("not-a-date", now)


# ---------------------------------------------------------------------------
# Relative strength
# ---------------------------------------------------------------------------


def test_rs_vs_spy_and_ranks():
    panel = _flat_panel()
    _set_path(panel, "SPY", {12: 100.0, 4: 102.0, 1: 104.0, 0: 105.0})
    _set_path(panel, "XLK", {12: 100.0, 4: 104.0, 1: 108.0, 0: 110.0})
    _set_path(panel, "XLU", {12: 100.0, 0: 95.0})
    result = screen.run_screen(panel, {}, ASOF)
    rows = result.sectors.set_index("ticker")
    assert rows.loc["XLK", "rs_12w"] == pytest.approx(1.10 / 1.05 - 1)
    assert rows.loc["XLK", "rs_4w"] == pytest.approx((110 / 104) / (105 / 102) - 1)
    assert rows.loc["XLK", "rs_1w"] == pytest.approx((110 / 108) / (105 / 104) - 1)
    assert rows.loc["XLU", "rs_12w"] == pytest.approx(0.95 / 1.05 - 1)
    assert rows.loc["XLK", "rank_12w"] == 1
    assert rows.loc["XLU", "rank_12w"] == 11
    assert result.sectors.iloc[0]["ticker"] == "XLK"
    assert list(result.sectors["rank"]) == list(range(1, 12))


def test_lookback_uses_prior_session_when_target_is_a_holiday():
    panel = _flat_panel()
    target = ASOF - pd.Timedelta(days=28)
    panel.loc[target, "SPY"] = 50.0
    panel = panel.drop(index=target)
    panel.loc[target - pd.Timedelta(days=1), "XLE"] = 80.0
    rows = screen.run_screen(panel, {}, ASOF).sectors.set_index("ticker")
    assert rows.loc["XLE", "ret_4w"] == pytest.approx(100 / 80 - 1)


def test_point_in_time_ignores_rows_after_asof():
    panel = _flat_panel(end="2026-12-04")
    _set_path(panel, "XLK", {12: 90.0, 0: 100.0})
    base = screen.run_screen(panel, {}, ASOF)
    later = pd.DataFrame(
        {t: 1_000.0 for t in panel.columns},
        index=pd.bdate_range("2026-12-07", periods=5),
    )
    fred = {"BAMLH0A0HYM2": (pd.Series([3.0, 99.0], index=pd.to_datetime(["2026-12-03", "2026-12-07"])), "live")}
    shifted = screen.run_screen(pd.concat([panel, later]), fred, ASOF)
    pd.testing.assert_frame_equal(
        base.sectors.drop(columns=["flag", "flag_reason"]),
        shifted.sectors.drop(columns=["flag", "flag_reason"]),
    )
    hy = next(m for m in shifted.macro if m.series_id == "BAMLH0A0HYM2")
    assert hy.level == 3.0


def test_stale_spy_leaves_price_metrics_missing():
    panel = _flat_panel(end="2026-11-20")
    result = screen.run_screen(panel, {}, ASOF)
    assert result.last_session is None
    assert result.sectors["rs_4w"].isna().all()
    assert result.regime.label == universe.UNDETERMINED


# ---------------------------------------------------------------------------
# Ratios
# ---------------------------------------------------------------------------


def test_defensive_cyclical_ratio_change_is_geo_mean_relative_return():
    panel = _flat_panel()
    for ticker, end_price in {"XLP": 110.0, "XLU": 120.0, "XLV": 100.0, "XLY": 90.0, "XLI": 100.0, "XLF": 100.0}.items():
        _set_path(panel, ticker, {12: 100.0, 0: end_price})
    result = screen.run_screen(panel, {}, ASOF)
    defensive = (1.10 * 1.20 * 1.00) ** (1 / 3)
    cyclical = (0.90 * 1.00 * 1.00) ** (1 / 3)
    assert result.def_cyc.changes[12] == pytest.approx(defensive / cyclical - 1)
    assert result.def_cyc.level == pytest.approx(defensive / cyclical)


def test_ratio_missing_when_member_absent():
    panel = _flat_panel().drop(columns=["CPER"])
    result = screen.run_screen(panel, {}, ASOF)
    assert result.copper_gold.status == "missing"
    assert result.copper_gold.changes == {1: None, 4: None, 12: None}
    assert result.breadth.status == "ok"


# ---------------------------------------------------------------------------
# Flags
# ---------------------------------------------------------------------------


def _flag_table(rows: list[tuple[str, float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"ticker": t, "rs_4w": rs4, "rs_4w_prev_week": prev, "rs_12w": rs12} for t, rs4, prev, rs12 in rows]
    )


def test_flags_rotating_in_and_rolling_over():
    table = _flag_table(
        [
            ("XLE", 0.03, 0.01, -0.02),  # rotating in
            ("XLF", -0.02, 0.01, 0.005),  # rolling over
            ("XLK", 0.03, 0.01, 0.05),  # 12w already strong: no flag
            ("XLU", 0.02, 0.04, -0.05),  # 4w falling: no flag
            ("XLB", -0.01, -0.02, 0.00),  # 4w rising: no flag
        ]
    )
    out = screen.flag_sectors(table).set_index("ticker")
    assert out.loc["XLE", "flag"] == universe.ROTATING_IN
    assert out.loc["XLF", "flag"] == universe.ROLLING_OVER
    assert out.loc[["XLK", "XLU", "XLB"], "flag"].eq("").all()
    assert "4w RS +3.0% (was +1.0% a week earlier) vs 12w RS -2.0%" == out.loc["XLE", "flag_reason"]


def test_flags_capped_at_three_by_divergence():
    table = _flag_table(
        [
            ("XLB", 0.01, 0.00, 0.00),
            ("XLC", 0.05, 0.00, 0.00),
            ("XLE", 0.04, 0.00, 0.00),
            ("XLF", -0.03, 0.00, 0.00),
            ("XLI", 0.02, 0.00, 0.00),
        ]
    )
    out = screen.flag_sectors(table)
    flagged = out.loc[out["flag"] != "", "ticker"].tolist()
    assert sorted(flagged) == ["XLC", "XLE", "XLF"]


def test_zero_flags_is_valid():
    out = screen.flag_sectors(_flag_table([("XLK", 0.03, 0.01, 0.10), ("XLU", None, 0.0, 0.0)]))
    assert (out["flag"] == "").all()


# ---------------------------------------------------------------------------
# Regime
# ---------------------------------------------------------------------------


def _ratio(changes: dict[int, float | None]) -> screen.RatioMetrics:
    return screen.RatioMetrics("r", "r", 1.0, changes)


def _hy(changes: dict[int, float | None]) -> screen.MacroMetrics:
    return screen.MacroMetrics("BAMLH0A0HYM2", "HY", "bp", "live", ASOF, 3.0, changes)


@pytest.mark.parametrize(
    ("trend_sign", "momentum_sign", "expected"),
    [
        (1, 1, universe.EXPANSION),
        (1, -1, universe.SLOWDOWN),
        (-1, -1, universe.CONTRACTION),
        (-1, 1, universe.RECOVERY),
    ],
)
def test_regime_quadrants(trend_sign, momentum_sign, expected):
    def risk_on(sign):
        return {12: 0.05 * trend_sign, 4: 0.05 * momentum_sign, 1: 0.0}

    def risk_off(sign):
        return {12: -0.05 * trend_sign, 4: -0.05 * momentum_sign, 1: 0.0}

    regime = screen.classify_regime(
        _ratio(risk_off(1)),  # defensives/cyclicals falls when risk-on
        _ratio(risk_on(1)),
        _hy({k: v * 100 for k, v in risk_off(1).items()}),
        _ratio(risk_on(1)),
    )
    assert regime.label == expected
    assert regime.trend_score == 4 * trend_sign
    assert regime.momentum_score == 4 * momentum_sign


def test_regime_tie_counts_as_not_positive():
    up = {12: 0.01, 4: 0.01}
    down = {12: -0.01, 4: -0.01}
    regime = screen.classify_regime(_ratio(up), _ratio(up), _hy({12: -5.0, 4: -5.0}), _ratio(down))
    # def/cyc up (-1), copper/gold up (+1), HY tighter (+1), RSP/SPY down (-1).
    assert regime.trend_score == 0
    assert regime.label == universe.CONTRACTION


def test_regime_needs_three_inputs_per_axis():
    missing = {12: None, 4: None}
    up = {12: 0.01, 4: 0.01}
    assert screen.classify_regime(_ratio(missing), _ratio(up), None, _ratio(up)).label == universe.UNDETERMINED
    three = screen.classify_regime(_ratio({12: -0.01, 4: -0.01}), _ratio(up), None, _ratio(up))
    assert three.label == universe.EXPANSION
    assert three.trend_score == 3


# ---------------------------------------------------------------------------
# Macro
# ---------------------------------------------------------------------------


def _spec(series_id: str) -> universe.FredSeries:
    return next(s for s in universe.FRED_SERIES if s.series_id == series_id)


def test_macro_respects_publication_lag_and_reports_bp():
    idx = pd.bdate_range(end="2026-12-04", periods=80)
    levels = pd.Series(np.linspace(3.0, 4.0, len(idx)), index=idx)
    out = screen.macro_metrics(_spec("BAMLH0A0HYM2"), levels, ASOF, "live")
    assert out.obs_date == pd.Timestamp("2026-12-03")
    then = levels.loc[: pd.Timestamp("2026-12-03") - pd.Timedelta(days=28)].iloc[-1]
    assert out.changes[4] == pytest.approx((levels.loc["2026-12-03"] - then) * 100)


def test_macro_dollar_uses_week_lag_and_pct_change():
    idx = pd.bdate_range(end="2026-12-04", periods=80)
    levels = pd.Series(100.0, index=idx)
    levels.loc["2026-11-27"] = 110.0
    out = screen.macro_metrics(_spec("DTWEXBGS"), levels, ASOF, "cache")
    assert out.obs_date == pd.Timestamp("2026-11-27")
    assert out.changes[1] == pytest.approx(0.10)


def test_macro_missing_when_stale_or_empty():
    stale = pd.Series([1.0], index=[pd.Timestamp("2026-10-01")])
    assert screen.macro_metrics(_spec("T10Y2Y"), stale, ASOF, "cache").status == "missing"
    empty = screen.macro_metrics(_spec("T10Y2Y"), pd.Series(dtype="float64"), ASOF, "missing")
    assert empty.status == "missing"
    assert empty.changes == {1: None, 4: None, 12: None}


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


def test_load_prices_falls_back_to_cache_and_cuts_at_asof(tmp_path):
    cached = _flat_panel(end="2026-12-11")
    cached.to_csv(tmp_path / loaders.PRICES_CACHE_NAME, index_label="date")

    def failing(*_a, **_k):
        raise OSError("offline")

    prices, sources = loaders.load_prices(["SPY", "XLK", "ZZZZ"], ASOF, tmp_path, downloader=failing)
    assert prices.index.max() == ASOF
    assert sources == {"SPY": "cache", "XLK": "cache", "ZZZZ": "missing"}


def test_load_prices_takes_whole_live_column_and_updates_cache(tmp_path):
    cached = _flat_panel()[["SPY", "XLK"]] * 2
    cached.to_csv(tmp_path / loaders.PRICES_CACHE_NAME, index_label="date")
    live = _flat_panel()[["SPY"]].iloc[-30:]

    prices, sources = loaders.load_prices(["SPY", "XLK"], ASOF, tmp_path, downloader=lambda *a: live)
    assert sources == {"SPY": "live", "XLK": "cache"}
    assert prices["SPY"].dropna().eq(100.0).all()
    assert len(prices["SPY"].dropna()) == 30
    written = pd.read_csv(tmp_path / loaders.PRICES_CACHE_NAME, index_col=0)
    assert set(written.columns) == {"SPY", "XLK"}


def test_offline_makes_no_download_calls(tmp_path):
    prices, sources = loaders.load_prices(["SPY"], ASOF, tmp_path, offline=True, downloader=_no_network)
    assert prices.empty and sources == {"SPY": "missing"}
    levels, source = loaders.load_fred("T10Y2Y", ASOF, tmp_path, offline=True, downloader=_no_network)
    assert levels.empty and source == "missing"


def test_load_fred_writes_cache_then_reuses_it(tmp_path):
    idx = pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-08"])
    live = pd.Series([0.1, 0.2, 0.3], index=idx)
    levels, source = loaders.load_fred("T10Y2Y", ASOF, tmp_path, downloader=lambda *a: live)
    assert source == "live" and list(levels) == [0.1, 0.2]
    again, source = loaders.load_fred("T10Y2Y", ASOF, tmp_path, offline=True)
    assert source == "cache" and list(again) == [0.1, 0.2]


# ---------------------------------------------------------------------------
# End to end on the committed Dec 4, 2026 fixture
# ---------------------------------------------------------------------------


@pytest.fixture()
def fixture_cache(tmp_path):
    cache = tmp_path / "cache"
    shutil.copytree(FIXTURES, cache)
    return cache


def test_fixture_run_writes_md_and_csv(script, fixture_cache, tmp_path):
    out = tmp_path / "out"
    result, md_path, csv_path = script.run(
        ASOF, out, fixture_cache, offline=True, price_downloader=_no_network, fred_downloader=_no_network
    )
    assert md_path == out / "2026-12-04.md"
    assert csv_path == out / "2026-12-04.csv"

    md = md_path.read_text(encoding="utf-8")
    assert md.startswith("# Sector screen: week ending 2026-12-04\n\n## Summary\n")
    summary = md.split("## Sector ranking")[0]
    assert "- Regime: **contraction**" in summary
    assert "XLF (Financials) rolling over" in summary
    assert "ISM new orders missing" in summary
    assert md.index("## Summary") < md.index("## Sector ranking") < md.index("## Regime")
    assert "trend > 0 and momentum > 0   -> expansion" in md

    frame = pd.read_csv(csv_path)
    assert list(frame.columns) == render.CSV_COLUMNS
    assert len(frame) == 11
    assert sorted(frame["ticker"]) == sorted(universe.SECTORS)
    assert frame["pct_above_50dma"].isna().all() and frame["pct_above_200dma"].isna().all()
    assert frame["rs_4w"].notna().all()
    assert frame["rank"].tolist() == list(range(1, 12))
    assert (frame["flag"].fillna("") != "").sum() == 1
    xli = frame.set_index("ticker").loc["XLI"]
    assert xli["rs_4w"] == pytest.approx(0.0594, abs=5e-4)
    assert result.regime.trend_score == -2
    assert result.regime.momentum_score == -1


def test_fixture_run_is_deterministic(script, fixture_cache, tmp_path):
    a = script.run(ASOF, tmp_path / "a", fixture_cache, offline=True)
    b = script.run(ASOF, tmp_path / "b", fixture_cache, offline=True)
    assert a[1].read_bytes() == b[1].read_bytes()
    assert a[2].read_bytes() == b[2].read_bytes()


def test_missing_macro_still_completes(script, fixture_cache, tmp_path):
    for path in fixture_cache.glob("fred_*.csv"):
        path.unlink()
    result, md_path, csv_path = script.run(ASOF, tmp_path / "out", fixture_cache, offline=True)
    assert all(m.status == "missing" for m in result.macro)
    md = md_path.read_text(encoding="utf-8")
    assert "BAMLH0A0HYM2 missing" in md
    assert "| HY OAS, ICE BofA (%) | BAMLH0A0HYM2 | missing |" in md
    # Three price-based votes remain, so the regime is still classified.
    assert result.regime.label != universe.UNDETERMINED
    assert csv_path.exists()


def test_main_with_no_data_writes_files_and_exits_1(script, tmp_path):
    out = tmp_path / "out"
    code = script.main(
        ["--asof", "2026-12-04", "--out-dir", str(out), "--cache-dir", str(tmp_path / "empty"), "--offline"]
    )
    assert code == 1
    md = (out / "2026-12-04.md").read_text(encoding="utf-8")
    assert "- Regime: **undetermined**" in md
    assert "prices missing for" in md
    assert len(pd.read_csv(out / "2026-12-04.csv")) == 11


def test_main_rejects_bad_asof(script, tmp_path):
    assert script.main(["--asof", "2026-13-40", "--out-dir", str(tmp_path)]) == 2
