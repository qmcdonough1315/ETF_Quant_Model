"""Unit tests for Databento IV bootstrap helpers (no network)."""

from __future__ import annotations

import importlib.util
import sys
from datetime import date, datetime
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pandas as pd

from modules.databento_iv_bootstrap import (
    SOURCE,
    bootstrap_eod_backwards,
    cbbo_df_to_option_day,
    estimate_cost_report,
    heuristic_eod_cbbo_cost,
    heuristic_full_session_cbbo_cost,
    latest_weekday,
    parse_occ_symbol,
    render_cost_markdown,
    run_bootstrap,
    trading_days,
)
from modules.thetadata_iv_bootstrap import AtmIvRow

ET = ZoneInfo("America/New_York")


def test_parse_occ_symbol():
    p = parse_occ_symbol("SPY   241115P00525000")
    assert p is not None
    assert p["root"] == "SPY"
    assert p["expiration"] == date(2024, 11, 15)
    assert p["right"] == "put"
    assert abs(p["strike"] - 525.0) < 1e-9


def test_spot_from_yfinance_uses_unadjusted_close():
    """Option spots must use raw Close (auto_adjust=False), not Adj Close."""
    from modules.databento_iv_bootstrap import spot_from_yfinance

    idx = pd.to_datetime(["2024-01-02", "2024-01-03"])
    frame = pd.DataFrame(
        {
            "Open": [100.0, 101.0],
            "High": [101.0, 102.0],
            "Low": [99.0, 100.0],
            "Close": [100.5, 101.5],
            "Adj Close": [80.0, 81.0],
            "Volume": [1_000_000, 1_100_000],
        },
        index=idx,
    )
    captured: dict = {}

    def fake_download(*_args, **kwargs):
        captured.update(kwargs)
        return frame

    with patch("yfinance.download", side_effect=fake_download):
        out = spot_from_yfinance("SPY", date(2024, 1, 2), date(2024, 1, 3))

    assert captured.get("auto_adjust") is False
    assert out[date(2024, 1, 2)] == 100.5
    assert out[date(2024, 1, 3)] == 101.5
    assert 80.0 not in out.values()
    assert 81.0 not in out.values()


def test_latest_weekday_skips_weekend():
    # Pin the clock so these dates are not "today" before the 16:15 ET cutoff.
    clock = datetime(2026, 11, 23, 17, 0, tzinfo=ET)
    assert latest_weekday(date(2026, 11, 22), now=clock) == date(2026, 11, 20)  # Sun → Fri
    assert latest_weekday(date(2026, 11, 20), now=clock) == date(2026, 11, 20)


def test_latest_weekday_steps_back_before_close():
    monday = date(2026, 11, 23)
    before = datetime(2026, 11, 23, 16, 14, tzinfo=ET)
    at_ready = datetime(2026, 11, 23, 16, 15, tzinfo=ET)
    after = datetime(2026, 11, 23, 16, 16, tzinfo=ET)
    # Monday before the session is settled → previous weekday (Friday).
    assert latest_weekday(now=before) == date(2026, 11, 20)
    assert latest_weekday(monday, now=before) == date(2026, 11, 20)
    assert latest_weekday(now=at_ready) == monday
    assert latest_weekday(now=after) == monday
    # Friday morning is not settled either.
    friday_morning = datetime(2026, 11, 20, 9, 0, tzinfo=ET)
    assert latest_weekday(now=friday_morning) == date(2026, 11, 19)
    # An explicit earlier date is left alone while today's session is still open.
    assert latest_weekday(date(2026, 11, 20), now=before) == date(2026, 11, 20)
    # Weekend still rolls back to Friday when the close rule does not apply.
    assert latest_weekday(date(2026, 11, 22), now=after) == date(2026, 11, 20)
    # A UTC clock is judged in America/New_York (EST in November, UTC-5).
    assert latest_weekday(now=datetime(2026, 11, 23, 20, 0, tzinfo=ZoneInfo("UTC"))) == date(
        2026, 11, 20
    )
    assert latest_weekday(now=datetime(2026, 11, 23, 21, 15, tzinfo=ZoneInfo("UTC"))) == monday


def test_cbbo_df_to_option_day_last_snapshot():
    df = pd.DataFrame(
        {
            "symbol": [
                "SPY   241115C00525000",
                "SPY   241115C00525000",
                "SPY   241115P00525000",
            ],
            "bid_px_00": [1.0, 1.2, 2.0],
            "ask_px_00": [1.1, 1.3, 2.2],
        }
    )
    out = cbbo_df_to_option_day(df)
    assert len(out) == 2
    call = out[out["right"] == "call"].iloc[0]
    assert abs(float(call["bid"]) - 1.2) < 1e-12  # last snapshot kept


def test_cost_heuristics_eod_cheaper_than_full_session():
    tickers = ["SPY", "QQQ"]
    start, end = date(2024, 1, 1), date(2024, 1, 31)
    eod = heuristic_eod_cbbo_cost(tickers, start, end)
    full = heuristic_full_session_cbbo_cost(tickers, start, end)
    assert eod > 0
    assert full > eod * 10


def test_estimate_report_markdown_without_api_key(monkeypatch):
    monkeypatch.delenv("DATABENTO_API_KEY", raising=False)
    report = estimate_cost_report(
        ["SPY", "QQQ"],
        start=date(2019, 11, 10),
        end=date(2025, 11, 10),
        budget_usd=125.0,
    )
    md = render_cost_markdown(report)
    assert "cbbo-1m" in md
    assert "$125" in md or "125" in md
    eod = next(x for x in report["lines"] if x["mode"] == "eod_window")
    full = next(x for x in report["lines"] if x["mode"] == "full_session")
    assert eod["cost_usd"] < full["cost_usd"]
    assert report["budget_packs"]
    assert any(p["name"] == "core3_full_history" for p in report["budget_packs"])
    assert "Budget packs" in md
    assert report["calibration"]["method"] == "heuristic"


def test_phase1_full_history_needs_budget_pack(monkeypatch):
    monkeypatch.delenv("DATABENTO_API_KEY", raising=False)
    from modules.options_sleeve import PHASE1_OPTIONABLE_ETFS

    report = estimate_cost_report(
        PHASE1_OPTIONABLE_ETFS,
        start=date(2019, 11, 10),
        end=date(2025, 11, 10),
        budget_usd=125.0,
    )
    eod = next(x for x in report["lines"] if x["mode"] == "eod_window")
    assert eod["fits_budget"] is False
    packs = {p["name"]: p for p in report["budget_packs"]}
    assert packs["core3_full_history"]["fits_budget"] is True
    assert packs["phase1_prefix_full_history"]["fits_budget"] is True
    assert len(packs["phase1_prefix_full_history"]["tickers"]) < len(PHASE1_OPTIONABLE_ETFS)
    assert "all_tickers_recent_window" in packs
    assert packs["all_tickers_recent_window"]["fits_budget"] is True


def test_backwards_is_day_major_and_stops_on_budget():
    """Newest day first; all tickers before older day; stop when day won't fit."""
    start, end = date(2024, 1, 2), date(2024, 1, 5)  # Tue–Fri
    tickers = ["SPY", "QQQ"]
    spots = {
        "SPY": {d: 100.0 for d in trading_days(start, end)},
        "QQQ": {d: 200.0 for d in trading_days(start, end)},
    }
    pulled: list[tuple[str, date]] = []

    def fake_cost(*, schema, symbols, start, end, stype_in="parent", api_key=None):
        # $0.40 per ticker EOD window — one full day (2 tickers) fits $1, second does not.
        return 0.4

    def fake_atm(ticker, day, spot, api_key=None, **_pricing):
        from modules.thetadata_iv_bootstrap import AtmIvRow

        pulled.append((ticker, day))
        return AtmIvRow(
            as_of_date=day,
            ticker=ticker,
            atm_iv=0.2,
            dte=30,
            call_iv=0.2,
            put_iv=0.2,
            spot=spot,
            call_strike=spot,
            put_strike=spot,
            call_mid=1.0,
            put_mid=1.0,
            source="test",
        )

    budget = [1.0]  # one full aligned day only
    with patch(
        "modules.databento_iv_bootstrap.spot_from_yfinance",
        side_effect=lambda t, *a, **k: spots[t],
    ), patch(
        "modules.databento_iv_bootstrap.get_cost_usd", side_effect=fake_cost
    ), patch(
        "modules.databento_iv_bootstrap._atm_row_for_day", side_effect=fake_atm
    ):
        rows = bootstrap_eod_backwards(
            tickers, start, end, budget_remaining=budget, pause_every=0
        )

    assert pulled == [("SPY", date(2024, 1, 5)), ("QQQ", date(2024, 1, 5))]
    assert len(rows) == 2
    assert abs(budget[0] - 0.2) < 1e-9


def _atm_row(ticker: str, day: date, spot: float, iv: float = 0.2) -> AtmIvRow:
    return AtmIvRow(
        as_of_date=day,
        ticker=ticker,
        atm_iv=iv,
        dte=30,
        call_iv=iv,
        put_iv=iv,
        spot=spot,
        call_strike=spot,
        put_strike=spot,
        call_mid=1.0,
        put_mid=1.0,
        source="test",
    )


def _spots_for(tickers, start, end):
    days = trading_days(start, end)
    return {t: {d: 100.0 for d in days} for t in tickers}


def _run_backwards(
    tickers,
    start,
    end,
    *,
    budget,
    fake_cost,
    fake_atm,
    sleep=None,
    checkpoint_path=None,
    overwrite=False,
    pause_every=0,
):
    spots = _spots_for(tickers, start, end)
    kwargs = dict(
        budget_remaining=budget,
        pause_every=pause_every,
        checkpoint_path=checkpoint_path,
        overwrite=overwrite,
    )
    if sleep is not None:
        kwargs["sleep"] = sleep
    with patch(
        "modules.databento_iv_bootstrap.spot_from_yfinance",
        side_effect=lambda t, *a, **k: spots[t],
    ), patch(
        "modules.databento_iv_bootstrap.get_cost_usd", side_effect=fake_cost
    ), patch(
        "modules.databento_iv_bootstrap._atm_row_for_day", side_effect=fake_atm
    ):
        return bootstrap_eod_backwards(tickers, start, end, **kwargs)


def test_get_cost_retries_with_backoff_then_continues():
    """Two transient get_cost failures sleep 1s then 2s; the third call proceeds."""
    day = date(2024, 1, 5)
    tickers = ["SPY", "QQQ"]
    state = {"n": 0}
    sleeps: list[float] = []

    def fake_cost(**_kwargs):
        state["n"] += 1
        if state["n"] <= 2:
            raise RuntimeError("rate limit")
        return 0.4

    def fake_atm(ticker, day, spot, api_key=None, **_pricing):
        return _atm_row(ticker, day, spot)

    rows = _run_backwards(
        tickers,
        day,
        day,
        budget=[10.0],
        fake_cost=fake_cost,
        fake_atm=fake_atm,
        sleep=lambda delay: sleeps.append(delay),
    )
    assert sleeps == [1.0, 2.0]
    assert state["n"] == 4  # 2 failures + SPY success + QQQ success
    assert [(r.ticker, r.as_of_date) for r in rows] == [("SPY", day), ("QQQ", day)]


def test_get_cost_failure_stops_and_reports_last_completed_day(capsys):
    """After 3 failures, stop. Do not skip the day and keep filling older history."""
    start, end = date(2024, 1, 3), date(2024, 1, 5)
    tickers = ["SPY", "QQQ"]
    calls: list[tuple[str, date]] = []
    pulled: list[tuple[str, date]] = []
    sleeps: list[float] = []

    def fake_cost(*, symbols, start, **_kwargs):
        day = start.date()
        calls.append((symbols[0], day))
        if day < date(2024, 1, 5):
            raise RuntimeError("metadata down")
        return 0.4

    def fake_atm(ticker, day, spot, api_key=None, **_pricing):
        pulled.append((ticker, day))
        return _atm_row(ticker, day, spot)

    budget = [10.0]
    rows = _run_backwards(
        tickers,
        start,
        end,
        budget=budget,
        fake_cost=fake_cost,
        fake_atm=fake_atm,
        sleep=lambda delay: sleeps.append(delay),
    )
    out = capsys.readouterr().out
    assert pulled == [("SPY", date(2024, 1, 5)), ("QQQ", date(2024, 1, 5))]
    assert [(r.ticker, r.as_of_date) for r in rows] == pulled
    assert sleeps == [1.0, 2.0]
    jan4 = [c for c in calls if c[1] == date(2024, 1, 4)]
    assert jan4 == [("SPY.OPT", date(2024, 1, 4))] * 3
    assert all(c[1] != date(2024, 1, 3) for c in calls)
    assert "after 3 attempts" in out
    assert "metadata down" in out
    assert "last fully completed day: 2024-01-05" in out
    # Jan 5 was charged (2 × $0.40). The failed day was not.
    assert abs(budget[0] - 9.2) < 1e-9


def test_partial_day_is_not_completed_and_writes_gaps(tmp_path, capsys):
    """A day counts only when every ticker produced a row. Failures go to gaps CSV."""
    start, end = date(2024, 1, 3), date(2024, 1, 5)
    tickers = ["SPY", "QQQ"]
    artifact = tmp_path / "atm_iv_databento_core3.csv"

    def fake_cost(**_kwargs):
        return 0.4

    def fake_atm(ticker, day, spot, api_key=None, **_pricing):
        if ticker == "QQQ" and day == date(2024, 1, 5):
            raise RuntimeError("download failed")
        if ticker == "QQQ" and day == date(2024, 1, 4):
            return None
        return _atm_row(ticker, day, spot)

    rows = _run_backwards(
        tickers,
        start,
        end,
        budget=[10.0],
        fake_cost=fake_cost,
        fake_atm=fake_atm,
        sleep=lambda _delay: None,
        checkpoint_path=artifact,
        pause_every=1,
    )
    out = capsys.readouterr().out
    got = [(r.ticker, r.as_of_date) for r in rows]
    assert got == [
        ("SPY", date(2024, 1, 5)),
        ("SPY", date(2024, 1, 4)),
        ("SPY", date(2024, 1, 3)),
        ("QQQ", date(2024, 1, 3)),
    ]
    status = [ln for ln in out.splitlines() if "fully completed days" in ln]
    assert len(status) == 3
    assert "0 fully completed days" in status[0]
    assert "oldest=None" in status[0]
    assert "0 fully completed days" in status[1]
    assert "oldest=None" in status[1]
    assert "1 fully completed days" in status[2]
    assert "oldest=2024-01-03" in status[2]

    gaps_path = tmp_path / "atm_iv_databento_core3.gaps.csv"
    assert gaps_path.exists()
    gaps = pd.read_csv(gaps_path)
    assert list(gaps.columns) == ["ticker", "day", "reason"]
    assert list(zip(gaps["ticker"], gaps["day"], gaps["reason"])) == [
        ("QQQ", "2024-01-05", "download failed"),
        ("QQQ", "2024-01-04", "no ATM IV row"),
    ]


def _prior_artifact_csv(path: Path) -> None:
    path.write_text(
        "as_of_date,ticker,atm_iv,dte,call_iv,put_iv,spot,"
        "call_strike,put_strike,call_mid,put_mid,source\n"
        "2024-01-02,SPY,0.11,30,0.11,0.11,100,100,100,1,1,prior\n"
        "2024-01-05,SPY,0.15,30,0.15,0.15,100,100,100,1,1,prior\n"
    )


def _indexed_rows(path: Path) -> dict[tuple[str, str], pd.Series]:
    frame = pd.read_csv(path)
    return {(str(r.as_of_date), str(r.ticker)): r for r in frame.itertuples(index=False)}


def test_checkpoint_merges_existing_artifact_keeping_newest(tmp_path):
    start, end = date(2024, 1, 2), date(2024, 1, 5)
    artifact = tmp_path / "atm_iv_databento_core3.csv"
    _prior_artifact_csv(artifact)

    def fake_cost(**_kwargs):
        return 0.4

    def fake_atm(ticker, day, spot, api_key=None, **_pricing):
        return _atm_row(ticker, day, spot, iv=0.2)

    # $1 fits one aligned day (2 × $0.40) and stops before 2024-01-04.
    _run_backwards(
        ["SPY", "QQQ"],
        start,
        end,
        budget=[1.0],
        fake_cost=fake_cost,
        fake_atm=fake_atm,
        checkpoint_path=artifact,
        pause_every=1,
    )
    rows = _indexed_rows(artifact)
    assert set(rows) == {
        ("2024-01-02", "SPY"),
        ("2024-01-05", "SPY"),
        ("2024-01-05", "QQQ"),
    }
    assert abs(float(rows[("2024-01-02", "SPY")].atm_iv) - 0.11) < 1e-9
    assert rows[("2024-01-02", "SPY")].source == "prior"
    # This run replaces the prior SPY row for the same day.
    assert abs(float(rows[("2024-01-05", "SPY")].atm_iv) - 0.2) < 1e-9
    assert rows[("2024-01-05", "SPY")].source == "test"
    assert rows[("2024-01-05", "QQQ")].source == "test"


def test_overwrite_replaces_existing_artifact(tmp_path):
    start, end = date(2024, 1, 2), date(2024, 1, 5)
    artifact = tmp_path / "atm_iv_databento_core3.csv"
    _prior_artifact_csv(artifact)

    def fake_cost(**_kwargs):
        return 0.4

    def fake_atm(ticker, day, spot, api_key=None, **_pricing):
        return _atm_row(ticker, day, spot, iv=0.2)

    _run_backwards(
        ["SPY", "QQQ"],
        start,
        end,
        budget=[1.0],
        fake_cost=fake_cost,
        fake_atm=fake_atm,
        checkpoint_path=artifact,
        overwrite=True,
        pause_every=1,
    )
    rows = _indexed_rows(artifact)
    assert set(rows) == {("2024-01-05", "SPY"), ("2024-01-05", "QQQ")}
    assert abs(float(rows[("2024-01-05", "SPY")].atm_iv) - 0.2) < 1e-9


def test_run_bootstrap_final_write_merges_and_overwrite_replaces(tmp_path, monkeypatch):
    """The post-loop artifact write must not drop rows the checkpoint merged."""
    monkeypatch.delenv("DATABENTO_API_KEY", raising=False)
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    start, end = date(2024, 1, 2), date(2024, 1, 5)
    tickers = ["SPY", "QQQ"]
    spots = _spots_for(tickers, start, end)

    def fake_cost(**_kwargs):
        return 0.4

    def fake_atm(ticker, day, spot, api_key=None, **_pricing):
        return _atm_row(ticker, day, spot, iv=0.2)

    merged = tmp_path / "merged.csv"
    replaced = tmp_path / "replaced.csv"
    _prior_artifact_csv(merged)
    _prior_artifact_csv(replaced)
    with patch(
        "modules.databento_iv_bootstrap.spot_from_yfinance",
        side_effect=lambda t, *a, **k: spots[t],
    ), patch(
        "modules.databento_iv_bootstrap.get_cost_usd", side_effect=fake_cost
    ), patch(
        "modules.databento_iv_bootstrap._atm_row_for_day", side_effect=fake_atm
    ):
        run_bootstrap(
            tickers,
            start=start,
            end=end,
            budget_usd=1.0,
            artifact_path=merged,
            backwards=True,
            overwrite=False,
        )
        run_bootstrap(
            tickers,
            start=start,
            end=end,
            budget_usd=1.0,
            artifact_path=replaced,
            backwards=True,
            overwrite=True,
        )

    kept = _indexed_rows(merged)
    assert ("2024-01-02", "SPY") in kept
    assert kept[("2024-01-02", "SPY")].source == "prior"
    assert abs(float(kept[("2024-01-02", "SPY")].atm_iv) - 0.11) < 1e-9
    assert abs(float(kept[("2024-01-05", "SPY")].atm_iv) - 0.2) < 1e-9
    assert kept[("2024-01-05", "SPY")].source == SOURCE
    assert ("2024-01-05", "QQQ") in kept
    assert 0.15 not in {float(r.atm_iv) for r in kept.values()}

    only_new = _indexed_rows(replaced)
    assert set(only_new) == {("2024-01-05", "SPY"), ("2024-01-05", "QQQ")}
    assert only_new[("2024-01-05", "SPY")].source == SOURCE


def _load_runner():
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_databento_iv_bootstrap.py"
    spec = importlib.util.spec_from_file_location("run_databento_iv_bootstrap_under_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cli_overwrite_flag(monkeypatch):
    mod = _load_runner()
    seen: list[dict] = []

    def fake_run(*_args, **kwargs):
        seen.append(kwargs)

    monkeypatch.setattr(mod, "run_bootstrap", fake_run)
    base = [
        "run_databento_iv_bootstrap.py",
        "--tickers",
        "SPY",
        "--start",
        "2024-01-02",
        "--end",
        "2024-01-05",
        "--backwards",
    ]
    monkeypatch.setattr(sys, "argv", base)
    mod.main()
    monkeypatch.setattr(sys, "argv", base + ["--overwrite"])
    mod.main()
    assert seen[0]["overwrite"] is False
    assert seen[1]["overwrite"] is True
    assert seen[0]["backwards"] is True
