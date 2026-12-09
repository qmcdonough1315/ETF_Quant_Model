"""Event study of catalyst dates versus VOO.

Fixtures live under tests/fixtures/. Prices are synthetic. Nothing here reads
a /workspace path or calls yfinance, Databento, ThetaData, or Supabase.
"""

from __future__ import annotations

import sys
import types
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from scripts.catalyst_calendar import Catalyst, load_catalysts
from scripts.catalyst_event_study import (
    ANCHORS,
    DEFAULT_POST,
    DEFAULT_PRE,
    download_closes,
    event_return_rows,
    main,
    prepare_closes,
    summarize_returns,
    upsert_snapshot,
)

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "catalyst_event_study_catalysts.csv"
PRICES = Path(__file__).resolve().parent / "fixtures" / "catalyst_event_study_prices.csv"
ROOT = Path(__file__).resolve().parents[1]
ASOF = date(2024, 9, 20)

# Upcoming rows that were already on the calendar before the historical seeds.
EXISTING_ROWS = (
    ("mofcom_ga_ge_sb", 1, date(2026, 11, 27), date(2026, 11, 19), "superseded", ("mofcom_ga_ge_sb", 2), 0, None, ("REMX",)),
    ("bls_nov_payrolls", 1, date(2026, 12, 4), date(2026, 11, 29), "held", None, 0, None, ("SHY",)),
    ("ferc_isone_er27_484", 1, date(2026, 12, 4), date(2026, 11, 27), "held", None, 0, None, ("GRID", "XLU")),
    ("broadcom_fq4", 1, date(2026, 12, 9), date(2026, 11, 29), "active", None, 0, None, ("SMH", "SOXX", "XLK")),
    ("fomc_dec_2026", 1, date(2026, 12, 9), date(2026, 11, 29), "active", None, 0, None, ("SHY", "IEF")),
    ("ercot_batch_zero", 1, date(2026, 12, 10), date(2026, 11, 27), "active", None, 0, None, ("SRVR", "GRID")),
    ("bls_nov_cpi", 1, date(2026, 12, 10), date(2026, 11, 29), "active", None, 0, None, ("SHY", "IEF")),
    ("oracle_fq2", 1, date(2026, 12, 14), date(2026, 12, 6), "active", None, 0, None, ("XLK",)),
    ("micron_fq1", 1, date(2026, 12, 17), date(2026, 11, 29), "active", None, 0, None, ("SMH", "SOXX")),
    ("puct_batch_zero", 1, date(2026, 12, 17), date(2026, 11, 27), "active", None, 0, None, ("SRVR", "GRID")),
    ("bea_gdp_q3_third", 1, date(2026, 12, 23), date(2026, 11, 29), "active", None, 0, None, ("IEF", "TLT")),
    ("doe_eo_14421", 1, date(2026, 12, 24), date(2026, 11, 27), "active", None, 0, None, ("GRID", "PAVE", "XLI")),
    ("skc_absolics_glass_core_qual", 1, date(2026, 12, 31), date(2026, 12, 4), "active", None, 0, None, ("SMH",)),
    ("spacex_tceq_construction", 1, date(2026, 12, 31), date(2026, 12, 4), "active", None, 0, None, ("XLU",)),
    ("nittobo_tglass_fukushima_start", 1, date(2027, 1, 1), date(2026, 12, 4), "active", None, 0, None, ("SMH", "SOXX")),
    ("mofcom_rare_earth_no58", 1, date(2027, 1, 10), date(2026, 11, 27), "active", None, 0, None, ("REMX", "LIT")),
    ("pentagon_china_magnet_ban", 1, date(2027, 1, 10), date(2026, 11, 29), "active", None, 0, None, ("REMX",)),
    ("taiwan_dec_monthly_sales", 1, date(2027, 1, 10), date(2026, 12, 6), "active", None, 0, None, ("SMH",)),
    ("texas_legislature", 1, date(2027, 1, 12), date(2026, 11, 27), "active", None, 0, None, ("SRVR",)),
    ("ferc_pjm_miso_comments", 1, date(2027, 1, 15), date(2026, 12, 4), "active", None, 0, None, ("GRID", "XLU")),
    ("bis_ifr_comment", 1, date(2027, 1, 19), date(2026, 11, 19), "active", None, 0, None, ("SMH", "SOXX")),
    ("texas_inauguration", 1, date(2027, 1, 19), date(2026, 11, 27), "active", None, 0, None, ("SRVR",)),
    ("mofcom_ga_ge_sb", 2, date(2027, 1, 27), date(2026, 11, 24), "active", None, 1, 3, ("REMX",)),
    ("be_contract_falsifier", 1, date(2027, 1, 31), date(2026, 12, 6), "active", None, 0, None, ("XLU", "XLI")),
    ("bis_ifr_90day_licence", 1, date(2027, 2, 17), date(2026, 11, 19), "active", None, 0, None, ("SMH", "SOXX")),
)

SEED_ROWS = (
    ("mofcom_ga_ge_2023", date(2023, 8, 1), date(2023, 7, 3), 29, ("REMX",)),
    ("mofcom_graphite_2023", date(2023, 12, 1), date(2023, 10, 20), 42, ("LIT",)),
    ("mofcom_sb_2024", date(2024, 9, 15), date(2024, 8, 15), 31, ("REMX",)),
    ("mofcom_us_dualuse_2024", date(2024, 12, 3), date(2024, 12, 3), 0, ("REMX",)),
    ("mofcom_re_mh_2025", date(2025, 4, 4), date(2025, 4, 4), 0, ("REMX",)),
)
SEED_SOURCE = "data/supply_shock/sources/historical-catalyst-seeds.md"
OFFICIAL_URLS = (
    "https://www.mofcom.gov.cn/zcfb/dwmygl/art/2023/art_52b9a321087f402bb3d310d18b07967e.html",
    "https://www.mofcom.gov.cn/zcfb/blgg/art/2023/art_f6b1bc49e2c8482f8eb749012bc66dec.html",
    "https://www.mofcom.gov.cn/zwgk/zcfb/art/2024/art_a4711acb06364199a3c5a06d7f2be6d8.html",
    "https://www.mofcom.gov.cn/zwgk/zcfb/art/2024/art_3d5e990b43424e60828030f58a547b60.html",
    "https://www.mofcom.gov.cn/zfxxgk/fdzdgknr/ztfl/blgg/art/2025/art_41ba05e0a9f24635a5fbc182b58aec00.html",
    "https://english.mofcom.gov.cn/Policies/AnnouncementsOrders/art/2025/art_0dd87cbee7b045bf93fabe6ab2faceee.html",
)


def _load_prices() -> pd.DataFrame:
    frame = pd.read_csv(PRICES, parse_dates=["date"]).set_index("date")
    return frame


def _study(anchors: tuple[str, ...] = ANCHORS, *, pre: int = DEFAULT_PRE, post: int = DEFAULT_POST, backfill: bool = True):
    rows = load_catalysts(FIXTURE)
    return event_return_rows(
        rows,
        _load_prices(),
        ASOF,
        pre=pre,
        post=post,
        anchors=anchors,
        backfill=backfill,
    )


def _one(frame: pd.DataFrame, catalyst_id: str, anchor: str, day: str, etf: str) -> pd.Series:
    hit = frame[
        (frame["catalyst_id"] == catalyst_id)
        & (frame["anchor"] == anchor)
        & (frame["date"] == day)
        & (frame["etf"] == etf)
    ]
    assert len(hit) == 1
    return hit.iloc[0]


def _catalyst(catalyst_id: str, effective: date, announced: date, *, status: str = "held") -> Catalyst:
    return Catalyst(
        catalyst_id=catalyst_id,
        version=1,
        kind="statutory_regulatory",
        title=catalyst_id,
        effective_date=effective,
        announced_date=announced,
        status=status,
        superseded_by=None,
        n_extensions=0,
        notice_days=0,
        linked_etfs=("REMX",),
        linked_names=("X",),
        source_path="tests/fixtures/catalyst_event_study_catalysts.csv",
        outcome="",
    )


def _panel(periods: int = 200):
    idx = pd.bdate_range("2024-01-02", periods=periods)
    steps = pd.Series(range(periods), dtype=float).to_numpy()
    prices = pd.DataFrame(
        {
            "VOO": 100.0 * (1.01 ** steps),
            "REMX": 100.0 * (1.02 ** steps),
        },
        index=idx,
    )
    return prices, idx


def test_fixtures_stay_inside_the_repo():
    for path in (FIXTURE, PRICES):
        assert path.is_file()
        assert path.parts[-2] == "fixtures"
        text = path.read_text()
        assert "/workspace" not in text
        assert "/workspace" not in str(path)
    assert DEFAULT_PRE == 60
    assert DEFAULT_POST == 20


def test_weekend_anchor_uses_the_next_session_and_a_session_stays_t0():
    rows, _notes = _study()
    effective = _one(rows, "wknd", "effective", "2024-09-16", "REMX")
    assert effective["days_to_catalyst"] == 0
    assert effective["abnormal_return"] == pytest.approx(0.0)
    assert (rows["date"] == "2024-09-15").sum() == 0
    # 2024-09-13 is a Friday in the fixture calendar, so the announced anchor stays there.
    announced = _one(rows, "wknd", "announced", "2024-09-13", "REMX")
    assert announced["days_to_catalyst"] == 0
    assert announced["etf_return"] == pytest.approx(0.20)
    assert announced["voo_return"] == pytest.approx(0.10)
    assert announced["abnormal_return"] == pytest.approx(0.10)
    before = _one(rows, "wknd", "effective", "2024-09-13", "REMX")
    assert before["days_to_catalyst"] == 1
    after = _one(rows, "wknd", "effective", "2024-09-17", "REMX")
    assert after["days_to_catalyst"] == -1
    assert after["abnormal_return"] == pytest.approx(0.10)


def test_missing_etf_close_is_omitted_and_the_run_completes():
    rows, notes = _study()
    assert not rows.empty
    gap = rows[(rows["catalyst_id"] == "gap") & (rows["etf"] == "LIT")]
    assert "2024-09-17" not in set(gap["date"])
    # The next session would be a two-day return if the missing close were filled in.
    assert "2024-09-18" not in set(gap["date"])
    kept = _one(rows, "gap", "effective", "2024-09-19", "LIT")
    assert kept["etf_return"] == pytest.approx(0.10)
    assert kept["abnormal_return"] == pytest.approx(0.0)
    remx = _one(rows, "gap", "effective", "2024-09-17", "REMX")
    assert remx["days_to_catalyst"] == 0
    assert remx["abnormal_return"] == pytest.approx(0.10)
    text = "\n".join(notes)
    assert "omitted LIT 2024-09-17" in text
    assert "omitted LIT 2024-09-18" in text


def test_cancelled_rows_are_skipped_and_superseded_versions_are_both_kept():
    rows, _notes = _study()
    ids = set(rows["catalyst_id"])
    assert "skip_cancel" not in ids
    assert "skip_blank" not in ids
    assert {"old"} <= ids
    versions = set(rows.loc[rows["catalyst_id"] == "old", "version"])
    assert versions == {1, 2}
    first = _one(rows, "old", "effective", "2024-09-16", "REMX")
    second = _one(rows, "old", "effective", "2024-09-19", "LIT")
    assert first["days_to_catalyst"] == 0
    assert second["days_to_catalyst"] == 0


def test_car_omits_a_missing_session_instead_of_filling_zero():
    rows = pd.DataFrame(
        [
            {"date": "2024-01-02", "catalyst_id": "a", "version": 1, "anchor": "effective", "days_to_catalyst": 2, "etf": "REMX", "etf_return": 0.02, "voo_return": 0.01, "abnormal_return": 0.01},
            {"date": "2024-01-03", "catalyst_id": "a", "version": 1, "anchor": "effective", "days_to_catalyst": 1, "etf": "REMX", "etf_return": 0.02, "voo_return": 0.01, "abnormal_return": 0.01},
            {"date": "2024-01-04", "catalyst_id": "a", "version": 1, "anchor": "effective", "days_to_catalyst": 0, "etf": "REMX", "etf_return": 0.02, "voo_return": 0.01, "abnormal_return": 0.01},
            {"date": "2024-01-03", "catalyst_id": "b", "version": 1, "anchor": "effective", "days_to_catalyst": 1, "etf": "LIT", "etf_return": 0.06, "voo_return": 0.01, "abnormal_return": 0.05},
            {"date": "2024-01-04", "catalyst_id": "b", "version": 1, "anchor": "effective", "days_to_catalyst": 0, "etf": "LIT", "etf_return": 0.06, "voo_return": 0.01, "abnormal_return": 0.05},
        ]
    )
    summary = summarize_returns(rows, ("effective",))
    overall = summary[(summary["scope"] == "overall") & (summary["section"] == "path")]

    def path(days_to: int) -> pd.Series:
        hit = overall[overall["days_to_catalyst"].astype(str) == str(days_to)]
        assert len(hit) == 1
        return hit.iloc[0]

    assert path(2)["n"] == 1
    assert path(2)["mean_ar"] == pytest.approx(0.01)
    assert path(2)["mean_car"] == pytest.approx(0.01)
    assert path(1)["n"] == 2
    assert path(1)["mean_ar"] == pytest.approx(0.03)
    assert path(1)["mean_car"] == pytest.approx(0.035)
    assert path(0)["mean_ar"] == pytest.approx(0.03)
    assert path(0)["mean_car"] == pytest.approx(0.065)
    buckets = summary[(summary["scope"] == "overall") & (summary["section"] == "bucket")]
    labels = list(buckets["bucket"])
    assert labels[:4] == ["31-60", "1-30", "0", "-1--20"]
    pre_event = buckets[buckets["bucket"] == "1-30"].iloc[0]
    assert pre_event["n"] == 3
    assert pre_event["mean_ar"] == pytest.approx((0.01 + 0.01 + 0.05) / 3)
    assert buckets[buckets["bucket"] == "0"].iloc[0]["mean_ar"] == pytest.approx(0.03)
    assert buckets[buckets["bucket"] == "31-60"].iloc[0]["n"] == 0
    per_a = summary[
        (summary["scope"] == "catalyst")
        & (summary["catalyst_id"] == "a")
        & (summary["section"] == "path")
        & (summary["days_to_catalyst"].astype(str) == "0")
    ]
    assert per_a.iloc[0]["mean_car"] == pytest.approx(0.03)


def test_bucket_edges_follow_the_calendar_sign():
    samples = []
    for days_to, abnormal in ((60, 0.04), (31, 0.02), (30, 0.03), (1, 0.01), (0, 0.05), (-1, -0.01), (-20, -0.03), (61, 0.09), (-21, -0.08)):
        samples.append(
            {
                "date": f"2024-01-{len(samples) + 1:02d}",
                "catalyst_id": "edge",
                "version": 1,
                "anchor": "announced",
                "days_to_catalyst": days_to,
                "etf": "REMX",
                "etf_return": abnormal,
                "voo_return": 0.0,
                "abnormal_return": abnormal,
            }
        )
    summary = summarize_returns(pd.DataFrame(samples), ("announced",))
    buckets = summary[(summary["scope"] == "overall") & (summary["section"] == "bucket")].set_index("bucket")
    assert list(buckets.index) == [">60", "31-60", "1-30", "0", "-1--20", "<-20"]
    assert buckets.loc["31-60", "n"] == 2
    assert buckets.loc["31-60", "mean_ar"] == pytest.approx(0.03)
    assert buckets.loc["1-30", "mean_ar"] == pytest.approx(0.02)
    assert buckets.loc["0", "mean_ar"] == pytest.approx(0.05)
    assert buckets.loc["-1--20", "n"] == 2
    assert buckets.loc["-1--20", "mean_ar"] == pytest.approx(-0.02)
    assert buckets.loc[">60", "n"] == 1
    assert buckets.loc["<-20", "n"] == 1


def test_anchor_before_the_panel_does_not_claim_the_first_session():
    prices, idx = _panel(periods=30)
    old = _catalyst("stale", date(2023, 8, 1), date(2023, 7, 3))
    rows, notes = event_return_rows(
        [old],
        prices,
        idx[-1].date(),
        anchors=("effective", "announced"),
        backfill=True,
    )
    assert rows.empty
    assert any("next session" in note and "stale" in note for note in notes)


def test_default_window_includes_t60_and_t_minus_20_only():
    prices, idx = _panel()
    t0 = 90
    catalyst = _catalyst("win", idx[t0].date(), idx[t0].date())
    rows, notes = event_return_rows(
        [catalyst],
        prices,
        idx[-1].date(),
        anchors=("effective",),
        backfill=True,
    )
    assert notes == []
    assert set(rows["days_to_catalyst"]) == set(range(-20, 61))
    assert rows.loc[rows["days_to_catalyst"] == 60, "date"].iloc[0] == idx[30].date().isoformat()
    assert rows.loc[rows["days_to_catalyst"] == 0, "date"].iloc[0] == idx[t0].date().isoformat()
    assert rows.loc[rows["days_to_catalyst"] == -20, "date"].iloc[0] == idx[110].date().isoformat()
    assert rows["abnormal_return"].map(lambda value: abs(value - 0.01)).max() < 1e-8

    tight, _notes = event_return_rows(
        [catalyst],
        prices,
        idx[-1].date(),
        pre=2,
        post=1,
        anchors=("effective",),
        backfill=True,
    )
    assert set(tight["days_to_catalyst"]) == {2, 1, 0, -1}

    cut, _notes = event_return_rows(
        [catalyst],
        prices,
        idx[t0].date(),
        anchors=("effective",),
        backfill=True,
    )
    assert cut["days_to_catalyst"].max() == 60
    assert cut["days_to_catalyst"].min() == 0


def test_no_backfill_keeps_only_windows_that_contain_asof():
    prices, idx = _panel()
    early = _catalyst("early", idx[10].date(), idx[10].date())
    missed, _notes = event_return_rows(
        [early],
        prices,
        idx[80].date(),
        pre=5,
        post=5,
        anchors=("effective",),
        backfill=False,
    )
    assert missed.empty
    filled, _notes = event_return_rows(
        [early],
        prices,
        idx[80].date(),
        pre=5,
        post=5,
        anchors=("effective",),
        backfill=True,
    )
    assert set(filled["days_to_catalyst"]) == set(range(-5, 6))

    future_day = pd.bdate_range(idx[50] + pd.Timedelta(days=1), periods=30)[-1].date()
    upcoming = _catalyst("soon", future_day, future_day)
    forward, _notes = event_return_rows(
        [upcoming],
        prices.loc[: idx[50]],
        idx[50].date(),
        pre=60,
        post=20,
        anchors=("effective",),
        backfill=False,
    )
    assert not forward.empty
    assert forward["days_to_catalyst"].min() == 30
    assert forward["days_to_catalyst"].max() == 60
    assert set(forward["date"]) <= set(idx[:51].strftime("%Y-%m-%d"))


def test_upsert_is_idempotent_and_replaces_a_changed_abnormal_return(tmp_path):
    path = tmp_path / "catalyst_event_returns.csv"
    first = pd.DataFrame(
        [
            {
                "date": "2024-09-16",
                "catalyst_id": "wknd",
                "version": 1,
                "anchor": "effective",
                "days_to_catalyst": 0,
                "etf": "REMX",
                "etf_return": 0.2,
                "voo_return": 0.1,
                "abnormal_return": 0.1,
            }
        ]
    )
    other = first.copy()
    other["etf"] = "LIT"
    other["abnormal_return"] = 0.05
    upsert_snapshot(path, pd.concat([first, other], ignore_index=True))
    again = upsert_snapshot(path, first)
    assert len(again) == 2
    changed = first.copy()
    changed["abnormal_return"] = -0.25
    changed["etf_return"] = -0.15
    combined = upsert_snapshot(path, changed)
    assert len(combined) == 2
    remx = combined[combined["etf"] == "REMX"].iloc[0]
    lit = combined[combined["etf"] == "LIT"].iloc[0]
    assert remx["abnormal_return"] == pytest.approx(-0.25)
    assert remx["etf_return"] == pytest.approx(-0.15)
    assert remx["days_to_catalyst"] == 0
    assert lit["abnormal_return"] == pytest.approx(0.05)
    reloaded = pd.read_csv(path)
    assert len(reloaded) == 2
    assert reloaded.duplicated(["date", "catalyst_id", "version", "anchor", "etf"]).sum() == 0


def test_download_retries_a_ticker_the_first_pull_dropped(monkeypatch):
    calls: list[list[str]] = []
    idx = pd.to_datetime(["2024-09-12", "2024-09-13"])

    def fake_fetch(tickers, _start):
        calls.append(list(tickers))
        data = {"VOO": [100.0, 110.0], "REMX": [50.0, 60.0], "LIT": [40.0, 42.0]}
        keep = [ticker for ticker in tickers if ticker in data]
        if calls == [["VOO", "REMX", "LIT"]]:
            keep = [ticker for ticker in keep if ticker != "LIT"]
        return pd.DataFrame({ticker: data[ticker] for ticker in keep}, index=idx)

    monkeypatch.setattr("scripts.catalyst_event_study.fetch_prices", fake_fetch)
    panel = download_closes(["VOO", "REMX", "LIT"], "2024-01-01")
    assert calls == [["VOO", "REMX", "LIT"], ["LIT"]]
    assert panel.loc[idx[-1], "LIT"] == pytest.approx(42.0)
    assert panel.loc[idx[-1], "VOO"] == pytest.approx(110.0)

    calls.clear()

    def complete_fetch(tickers, _start):
        calls.append(list(tickers))
        return pd.DataFrame({"VOO": [100.0, 110.0]}, index=idx)

    monkeypatch.setattr("scripts.catalyst_event_study.fetch_prices", complete_fetch)
    panel = download_closes(["VOO"], "2024-01-01")
    assert calls == [["VOO"]]
    assert panel.loc[idx[-1], "VOO"] == pytest.approx(110.0)


def test_prepare_closes_reads_an_adjusted_close_panel():
    idx = pd.to_datetime(["2024-09-12", "2024-09-13"])
    raw = pd.DataFrame(
        {
            ("Close", "VOO"): [10.0, 11.0],
            ("Close", "REMX"): [5.0, 6.0],
            ("Open", "VOO"): [9.0, 10.0],
            ("Open", "REMX"): [4.0, 5.0],
        },
        index=idx,
    )
    raw.columns = pd.MultiIndex.from_tuples(raw.columns)
    closes = prepare_closes(raw, ["VOO", "REMX"])
    assert list(closes.columns) == ["VOO", "REMX"]
    assert closes.loc[idx[-1], "VOO"] == pytest.approx(11.0)
    assert closes.loc[idx[-1], "REMX"] == pytest.approx(6.0)


def test_cli_writes_the_report_without_calling_yfinance(monkeypatch, tmp_path, capsys):
    calls: list[object] = []

    def boom(*_args, **_kwargs):
        raise AssertionError("yfinance download was called")

    fake = types.ModuleType("yfinance")
    fake.download = boom
    monkeypatch.setitem(sys.modules, "yfinance", fake)

    def fake_fetch(tickers, start):
        calls.append((tuple(tickers), start))
        return _load_prices()

    monkeypatch.setattr("scripts.catalyst_event_study.fetch_prices", fake_fetch)
    snapshot = tmp_path / "catalyst_event_returns.csv"
    report_dir = tmp_path / "out"
    argv = [
        "--asof",
        "2024-09-20",
        "--csv",
        str(FIXTURE),
        "--snapshot",
        str(snapshot),
        "--report-dir",
        str(report_dir),
    ]
    main(argv)
    main(argv)
    captured = capsys.readouterr()
    assert "omitted LIT 2024-09-17" in captured.err
    assert "31-60" in captured.out
    assert "1-30" in captured.out
    assert "-1--20" in captured.out
    assert calls
    assert "VOO" in calls[0][0]
    saved = pd.read_csv(snapshot)
    assert saved.duplicated(["date", "catalyst_id", "version", "anchor", "etf"]).sum() == 0
    assert {"date", "catalyst_id", "version", "anchor", "days_to_catalyst", "etf", "etf_return", "voo_return", "abnormal_return"} <= set(saved.columns)
    report_csv = (report_dir / "catalyst_event_study_2024-09-20.csv").read_text()
    report_md = (report_dir / "catalyst_event_study_2024-09-20.md").read_text()
    for text in (report_csv, report_md):
        assert "days_to_catalyst" in text
        assert "mean_car" in text or "mean_car" in report_csv
        for label in ("31-60", "1-30", "0", "-1--20"):
            assert label in text
        assert "effective" in text and "announced" in text
        assert "wknd" in text
    assert "overall" in report_csv
    assert "Overall" in report_md
    assert "Per catalyst" in report_md
    wknd = summarize_returns(saved, ANCHORS)
    car = wknd[
        (wknd["scope"] == "catalyst")
        & (wknd["catalyst_id"] == "wknd")
        & (wknd["anchor"] == "effective")
        & (wknd["section"] == "path")
        & (wknd["days_to_catalyst"].astype(str) == "0")
    ]
    assert car.iloc[0]["mean_car"] == pytest.approx(0.10)


def test_historical_seeds_keep_the_upcoming_calendar():
    text = (ROOT / "data" / "supply_shock" / "catalysts.csv").read_text()
    note = (ROOT / SEED_SOURCE).read_text()
    assert "/workspace" not in text
    assert "/workspace" not in note
    for url in OFFICIAL_URLS:
        assert url in note
    rows = load_catalysts(ROOT / "data" / "supply_shock" / "catalysts.csv")
    by_key = {(row.catalyst_id, row.version): row for row in rows}
    assert set(by_key) == {(item[0], item[1]) for item in EXISTING_ROWS} | {(item[0], 1) for item in SEED_ROWS}
    for catalyst_id, version, effective, announced, status, superseded_by, n_extensions, notice_days, linked in EXISTING_ROWS:
        row = by_key[(catalyst_id, version)]
        assert row.effective_date == effective
        assert row.announced_date == announced
        assert row.status == status
        assert row.superseded_by == superseded_by
        assert row.n_extensions == n_extensions
        assert row.notice_days == notice_days
        assert row.linked_etfs == linked
    for catalyst_id, effective, announced, notice_days, linked in SEED_ROWS:
        row = by_key[(catalyst_id, 1)]
        assert row.kind == "statutory_regulatory"
        assert row.status == "held"
        assert row.superseded_by is None
        assert row.n_extensions == 0
        assert row.notice_days == notice_days
        assert row.effective_date == effective
        assert row.announced_date == announced
        assert row.linked_etfs == linked
        assert row.source_path == SEED_SOURCE
        assert (ROOT / row.source_path).is_file()
        assert (effective - announced).days == notice_days
