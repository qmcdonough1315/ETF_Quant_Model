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
    DEFAULT_COST_ESTIMATE_PATH,
    SOURCE,
    bootstrap_eod_backwards,
    bootstrap_symbol_eod,
    cbbo_df_to_option_day,
    default_iv_artifact_path,
    default_iv_history_dir,
    estimate_cost_report,
    filled_atm_keys,
    heuristic_eod_cbbo_cost,
    heuristic_full_session_cbbo_cost,
    latest_weekday,
    parse_occ_symbol,
    read_gap_requests,
    render_cost_markdown,
    run_bootstrap,
    run_cost_estimate,
    trading_days,
)
from modules.thetadata_iv_bootstrap import AtmIvRow

ET = ZoneInfo("America/New_York")


def test_default_iv_history_dir_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("ETF_IV_HISTORY_DIR", str(tmp_path / "iv"))
    assert default_iv_history_dir() == tmp_path / "iv"
    assert default_iv_artifact_path("atm_iv_databento_xlk.csv") == (
        tmp_path / "iv" / "atm_iv_databento_xlk.csv"
    )


def test_default_iv_history_dir_falls_back_to_repo_relative(monkeypatch):
    monkeypatch.delenv("ETF_IV_HISTORY_DIR", raising=False)
    with patch(
        "modules.databento_iv_bootstrap._LOCAL_MAC_IV_HISTORY_DIR",
        Path("/nonexistent/Users/Quinn/Developer/ETF_Quant_Model/data/option_iv_history"),
    ):
        assert default_iv_history_dir() == Path("data/option_iv_history")
        assert default_iv_artifact_path().name == "atm_iv_databento.csv"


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


def test_run_cost_estimate_defaults_to_repo_relative_path(tmp_path, monkeypatch):
    """No API key: heuristic report lands under data/option_iv_history/."""
    monkeypatch.delenv("DATABENTO_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    assert DEFAULT_COST_ESTIMATE_PATH == Path(
        "data/option_iv_history/databento_iv_cost_estimate.md"
    )
    assert not DEFAULT_COST_ESTIMATE_PATH.is_absolute()

    report = run_cost_estimate(
        tickers=["SPY"],
        start=date(2024, 1, 2),
        end=date(2024, 1, 3),
        budget_usd=125.0,
    )

    md = tmp_path / DEFAULT_COST_ESTIMATE_PATH
    sidecar = md.with_suffix(".json")
    assert md.is_file()
    assert sidecar.is_file()
    assert sidecar.parent == md.parent
    assert "cbbo-1m" in md.read_text()
    assert report["calibration"]["method"] == "heuristic"
    assert "/opt/cursor" not in str(md)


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
    assert seen[0]["days_from_gaps"] is None
    assert seen[0]["skip_existing"] is None


class _Frame:
    def __init__(self, frame: pd.DataFrame):
        self._frame = frame

    def to_df(self) -> pd.DataFrame:
        return self._frame


class FakeHistorical:
    """Stand-in for databento.Historical. Tests must not open a real client."""

    def __init__(self, cost_fn, range_fn):
        self.metadata = self
        self.timeseries = self
        self.cost_calls: list[dict] = []
        self.range_calls: list[dict] = []
        self._cost_fn = cost_fn
        self._range_fn = range_fn

    def get_cost(self, **kwargs):
        self.cost_calls.append(kwargs)
        return self._cost_fn(kwargs)

    def get_range(self, **kwargs):
        self.range_calls.append(kwargs)
        return self._range_fn(kwargs)


def _forbid_real_client(monkeypatch) -> None:
    monkeypatch.delenv("DATABENTO_API_KEY", raising=False)
    monkeypatch.delenv("FRED_API_KEY", raising=False)

    def boom(*_args, **_kwargs):
        raise AssertionError("real Databento client constructed")

    monkeypatch.setattr("modules.databento_iv_bootstrap._client", boom)


def _patch_spots(monkeypatch, spots_by_ticker: dict) -> None:
    monkeypatch.setattr(
        "modules.databento_iv_bootstrap.spot_from_yfinance",
        lambda ticker, *_args, **_kwargs: spots_by_ticker[ticker],
    )


def test_read_gap_requests_accepts_both_schemas(tmp_path):
    both = tmp_path / "both.csv"
    both.write_text(
        "ticker,day,reason,symbol,date\n"
        "SPY,2024-01-02,no trades,IGNORE,1999-01-01\n"
        ",,,QQQ,2024-01-03\n"
        "IWM,2024-01-04,x,NOPE,1999-01-01\n"
        "spy,2024-01-02,dup,,\n"
        ",not-a-date,,XLK,2024-02-01\n"
    )
    assert read_gap_requests(both) == [
        ("SPY", date(2024, 1, 2)),
        ("QQQ", date(2024, 1, 3)),
        ("IWM", date(2024, 1, 4)),
        ("XLK", date(2024, 2, 1)),
    ]
    symbol_date = tmp_path / "symbol_date.csv"
    symbol_date.write_text("symbol,date\nxlk,2024-05-01\nXLK,2024-05-01\n")
    assert read_gap_requests(symbol_date) == [("XLK", date(2024, 5, 1))]
    gaps = tmp_path / "gaps.csv"
    gaps.write_text("ticker,day,reason\nqqq,2024-06-03,no trades\n")
    assert read_gap_requests(gaps) == [("QQQ", date(2024, 6, 3))]
    bad = tmp_path / "bad.csv"
    bad.write_text("foo,bar\n1,2\n")
    try:
        read_gap_requests(bad)
    except SystemExit as exc:
        assert "ticker and day" in str(exc)
    else:
        raise AssertionError("expected SystemExit")
    have = tmp_path / "have.csv"
    have.write_text(
        "as_of_date,ticker,atm_iv\n"
        "2024-01-02,spy,0\n"
        "2024-01-03,QQQ,\n"
        "2024-01-04,IWM,nan\n"
    )
    assert filled_atm_keys(have) == {("SPY", "2024-01-02")}


def test_forward_retries_cost_and_writes_gap_reasons(tmp_path, monkeypatch):
    """Forward mode retries get_cost and records why a day produced no row."""
    _forbid_real_client(monkeypatch)
    spots = {
        date(2024, 1, 2): 100.0,
        date(2024, 1, 4): 100.0,
        date(2024, 1, 5): 100.0,
        date(2024, 1, 8): 100.0,
    }
    monkeypatch.setattr(
        "modules.databento_iv_bootstrap.spot_from_yfinance",
        lambda *_args, **_kwargs: spots,
    )
    state = {"n": 0}
    sleeps: list[float] = []
    far = pd.DataFrame(
        {
            "symbol": ["SPY   241115C00500000", "SPY   241115P00500000"],
            "bid_px_00": [1.0, 1.0],
            "ask_px_00": [1.1, 1.1],
        }
    )

    def cost_fn(_kwargs):
        state["n"] += 1
        if state["n"] <= 3:
            raise RuntimeError("metadata down")
        return 0.1

    def range_fn(kwargs):
        day = kwargs["start"].date()
        if day == date(2024, 1, 8):
            raise RuntimeError("gateway timeout")
        if day == date(2024, 1, 4):
            return _Frame(pd.DataFrame())
        if day == date(2024, 1, 5):
            return _Frame(far)
        raise AssertionError(f"unexpected download {day}")

    client = FakeHistorical(cost_fn, range_fn)
    artifact = tmp_path / "atm_iv_databento.csv"
    budget = [10.0]
    rows = bootstrap_symbol_eod(
        "SPY",
        date(2024, 1, 2),
        date(2024, 1, 8),
        budget_remaining=budget,
        pause_every=0,
        client=client,
        sleep=lambda delay: sleeps.append(delay),
        checkpoint_path=artifact,
    )
    assert rows == []
    assert sleeps == [1.0, 2.0]
    assert [call["start"].date() for call in client.cost_calls] == [
        date(2024, 1, 2),
        date(2024, 1, 2),
        date(2024, 1, 2),
        date(2024, 1, 4),
        date(2024, 1, 5),
        date(2024, 1, 8),
    ]
    assert [call["symbols"] for call in client.cost_calls] == [["SPY.OPT"]] * 6
    assert [call["start"].date() for call in client.range_calls] == [
        date(2024, 1, 4),
        date(2024, 1, 5),
        date(2024, 1, 8),
    ]
    assert abs(budget[0] - 9.7) < 1e-9
    gaps = pd.read_csv(tmp_path / "atm_iv_databento.gaps.csv")
    assert list(gaps.columns) == ["ticker", "day", "reason"]
    assert list(zip(gaps["ticker"], gaps["day"], gaps["reason"])) == [
        ("SPY", "2024-01-02", "API error: metadata down"),
        ("SPY", "2024-01-03", "spot missing"),
        ("SPY", "2024-01-04", "no trades"),
        ("SPY", "2024-01-05", "no strikes near spot"),
        ("SPY", "2024-01-08", "API error: gateway timeout"),
    ]


def test_forward_missing_api_key_stops_after_one_day(tmp_path, monkeypatch):
    """A missing key is retried, recorded, and does not walk the rest of the window."""
    monkeypatch.delenv("DATABENTO_API_KEY", raising=False)
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.setattr(
        "modules.databento_iv_bootstrap.spot_from_yfinance",
        lambda *_args, **_kwargs: {date(2024, 1, 2): 100.0, date(2024, 1, 3): 100.0},
    )
    sleeps: list[float] = []
    artifact = tmp_path / "atm_iv.csv"
    rows = bootstrap_symbol_eod(
        "SPY",
        date(2024, 1, 2),
        date(2024, 1, 3),
        budget_remaining=[10.0],
        pause_every=0,
        sleep=lambda delay: sleeps.append(delay),
        checkpoint_path=artifact,
    )
    assert rows == []
    assert sleeps == [1.0, 2.0]
    gaps = pd.read_csv(tmp_path / "atm_iv.gaps.csv")
    assert list(gaps["day"]) == ["2024-01-02"]
    assert str(gaps["reason"].iloc[0]).startswith("API error:")
    assert "DATABENTO_API_KEY is not set" in str(gaps["reason"].iloc[0])


def test_skip_existing_does_not_request_filled_days(tmp_path, monkeypatch):
    _forbid_real_client(monkeypatch)
    artifact = tmp_path / "atm_iv.csv"
    artifact.write_text(
        "as_of_date,ticker,atm_iv,dte,call_iv,put_iv,spot,"
        "call_strike,put_strike,call_mid,put_mid,source\n"
        "2024-01-02,SPY,0.18,30,0.18,0.18,100,100,100,1,1,prior\n"
        "2024-01-03,QQQ,,30,,,,,1,1,prior\n"
    )
    gaps = tmp_path / "gaps.csv"
    gaps.write_text(
        "ticker,day,reason\n"
        "SPY,2024-01-02,missing\n"
        "SPY,2024-01-03,missing\n"
        "QQQ,2024-01-03,missing\n"
        "SPY,2024-01-03,duplicate\n"
    )
    requested: list[tuple[str, date]] = []

    def fake_atm(ticker, day, spot, api_key=None, **_kwargs):
        requested.append((ticker, day))
        return _atm_row(ticker, day, spot, iv=0.22)

    client = FakeHistorical(
        lambda _kwargs: 0.1,
        lambda _kwargs: (_ for _ in ()).throw(AssertionError("download")),
    )
    monkeypatch.setattr("modules.databento_iv_bootstrap._atm_row_for_day", fake_atm)
    _patch_spots(
        monkeypatch,
        {
            "SPY": {date(2024, 1, 2): 100.0, date(2024, 1, 3): 100.0},
            "QQQ": {date(2024, 1, 3): 200.0},
        },
    )
    run_bootstrap(
        ["SPY", "QQQ", "IWM"],
        start=date(2019, 11, 10),
        end=date(2025, 11, 10),
        budget_usd=1.0,
        artifact_path=artifact,
        days_from_gaps=gaps,
        skip_existing=artifact,
        client=client,
        sleep=lambda _delay: None,
    )
    assert requested == [("SPY", date(2024, 1, 3)), ("QQQ", date(2024, 1, 3))]
    assert [(call["symbols"], call["start"].date()) for call in client.cost_calls] == [
        (["SPY.OPT"], date(2024, 1, 3)),
        (["QQQ.OPT"], date(2024, 1, 3)),
    ]
    assert client.range_calls == []
    rows = _indexed_rows(artifact)
    assert abs(float(rows[("2024-01-02", "SPY")].atm_iv) - 0.18) < 1e-9
    assert rows[("2024-01-02", "SPY")].source == "prior"
    assert abs(float(rows[("2024-01-03", "SPY")].atm_iv) - 0.22) < 1e-9
    assert rows[("2024-01-03", "SPY")].source == SOURCE
    assert rows[("2024-01-03", "QQQ")].source == SOURCE
    assert not (tmp_path / "atm_iv.gaps.csv").exists()


def test_permanent_gap_reasons_are_not_requested_again(tmp_path, monkeypatch):
    """Empty-chain and holiday rows stay unbought. An API error is retried once."""
    _forbid_real_client(monkeypatch)
    requested: list[tuple[str, date]] = []

    def fake_atm(ticker, day, spot, api_key=None, **_kwargs):
        requested.append((ticker, day))
        return _atm_row(ticker, day, spot, iv=0.25)

    client = FakeHistorical(
        lambda _kwargs: 0.1,
        lambda _kwargs: (_ for _ in ()).throw(AssertionError("atm is patched")),
    )
    monkeypatch.setattr("modules.databento_iv_bootstrap._atm_row_for_day", fake_atm)
    _patch_spots(
        monkeypatch,
        {
            "SPY": {date(2024, 1, 2): 100.0, date(2024, 1, 3): 100.0},
            "QQQ": {date(2024, 1, 3): 200.0},
            "IWM": {date(2024, 1, 4): 50.0},
            "XLK": {date(2024, 1, 5): 80.0},
            "XLF": {date(2024, 1, 8): 40.0},
        },
    )
    gaps = tmp_path / "gaps.csv"
    gaps.write_text(
        "ticker,day,reason\n"
        "SPY,2024-01-02,no trades\n"
        "SPY,2024-01-03,no strikes near spot\n"
        "QQQ,2024-01-03,spot missing\n"
        "IWM,2024-01-04,no ATM IV row\n"
        "XLK,2024-01-05,API error: timeout\n"
        "XLF,2024-01-08,\n"
    )
    artifact = tmp_path / "book.csv"
    run_bootstrap(
        ["SPY"],
        start=date(2019, 11, 10),
        end=date(2025, 11, 10),
        budget_usd=5.0,
        artifact_path=artifact,
        days_from_gaps=gaps,
        client=client,
        sleep=lambda _delay: None,
    )
    assert requested == [("XLK", date(2024, 1, 5)), ("XLF", date(2024, 1, 8))]
    assert [call["start"].date() for call in client.cost_calls] == [
        date(2024, 1, 5),
        date(2024, 1, 8),
    ]
    assert client.range_calls == []


def test_explicit_days_budget_stops_the_run(tmp_path, monkeypatch):
    """A wide --start/--end must not price the gaps file, and --budget stops it."""
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.setenv("DATABENTO_API_KEY", "test-not-real")
    requested: list[tuple[str, date]] = []
    client = FakeHistorical(
        lambda _kwargs: 0.6,
        lambda _kwargs: (_ for _ in ()).throw(AssertionError("download")),
    )
    opened: list[str] = []

    def fake_open(api_key=None):
        opened.append(api_key)
        return client

    monkeypatch.setattr("modules.databento_iv_bootstrap._client", fake_open)

    def fake_atm(ticker, day, spot, api_key=None, **_kwargs):
        requested.append((ticker, day))
        return _atm_row(ticker, day, spot)

    monkeypatch.setattr("modules.databento_iv_bootstrap._atm_row_for_day", fake_atm)
    spots = {
        date(2024, 1, 2): 100.0,
        date(2024, 1, 3): 100.0,
        date(2024, 1, 4): 100.0,
    }
    monkeypatch.setattr(
        "modules.databento_iv_bootstrap.spot_from_yfinance",
        lambda *_args, **_kwargs: spots,
    )
    gaps = tmp_path / "gaps.csv"
    gaps.write_text(
        "symbol,date\nSPY,2024-01-02\nSPY,2024-01-03\nQQQ,2024-01-04\n"
    )
    artifact = tmp_path / "out.csv"
    run_bootstrap(
        ["XLK", "XLF"],
        start=date(2019, 11, 10),
        end=date(2025, 11, 10),
        budget_usd=1.0,
        artifact_path=artifact,
        days_from_gaps=gaps,
    )
    assert opened == ["test-not-real"]
    assert [call["start"].date() for call in client.cost_calls] == [
        date(2024, 1, 2),
        date(2024, 1, 3),
    ]
    assert requested == [("SPY", date(2024, 1, 2))]
    assert client.range_calls == []
    assert set(_indexed_rows(artifact)) == {("2024-01-02", "SPY")}
    assert not (tmp_path / "out.gaps.csv").exists()


def test_explicit_days_failed_day_is_in_the_gaps_csv(tmp_path, monkeypatch):
    _forbid_real_client(monkeypatch)
    requested: list[tuple[str, date]] = []

    def fake_atm(ticker, day, spot, api_key=None, **_kwargs):
        requested.append((ticker, day))
        if day == date(2024, 1, 2):
            raise RuntimeError("gateway timeout")
        return _atm_row(ticker, day, spot, iv=0.3)

    client = FakeHistorical(
        lambda _kwargs: 0.1,
        lambda _kwargs: (_ for _ in ()).throw(AssertionError("atm is patched")),
    )
    monkeypatch.setattr("modules.databento_iv_bootstrap._atm_row_for_day", fake_atm)
    _patch_spots(
        monkeypatch,
        {
            "SPY": {date(2024, 1, 2): 100.0},
            "QQQ": {date(2024, 1, 3): 200.0},
        },
    )
    gaps = tmp_path / "in.csv"
    gaps.write_text("ticker,day,reason\nSPY,2024-01-02,old\nQQQ,2024-01-03,old\n")
    artifact = tmp_path / "book.csv"
    run_bootstrap(
        ["SPY"],
        start=date(2019, 11, 10),
        end=date(2025, 11, 10),
        budget_usd=5.0,
        artifact_path=artifact,
        days_from_gaps=gaps,
        client=client,
        sleep=lambda _delay: None,
    )
    assert requested == [("SPY", date(2024, 1, 2)), ("QQQ", date(2024, 1, 3))]
    assert [call["start"].date() for call in client.cost_calls] == [
        date(2024, 1, 2),
        date(2024, 1, 3),
    ]
    got = pd.read_csv(tmp_path / "book.gaps.csv")
    assert list(got.columns) == ["ticker", "day", "reason"]
    assert list(zip(got["ticker"], got["day"], got["reason"])) == [
        ("SPY", "2024-01-02", "API error: gateway timeout"),
    ]
    kept = _indexed_rows(artifact)
    assert set(kept) == {("2024-01-03", "QQQ")}
    assert kept[("2024-01-03", "QQQ")].source == SOURCE


def test_explicit_days_merge_on_as_of_and_ticker_unless_overwrite(tmp_path, monkeypatch):
    _forbid_real_client(monkeypatch)

    def fake_atm(ticker, day, spot, api_key=None, **_kwargs):
        return _atm_row(ticker, day, spot, iv=0.2)

    client = FakeHistorical(
        lambda _kwargs: 0.05,
        lambda _kwargs: (_ for _ in ()).throw(AssertionError("atm is patched")),
    )
    monkeypatch.setattr("modules.databento_iv_bootstrap._atm_row_for_day", fake_atm)
    _patch_spots(monkeypatch, {"SPY": {date(2024, 1, 2): 100.0}})
    header = (
        "as_of_date,ticker,atm_iv,dte,call_iv,put_iv,spot,"
        "call_strike,put_strike,call_mid,put_mid,source\n"
        "2024-01-02,spy,0.11,30,0.11,0.11,100,100,100,1,1,prior\n"
        "2024-01-04,SPY,0.15,30,0.15,0.15,100,100,100,1,1,prior\n"
    )
    merged = tmp_path / "merged.csv"
    replaced = tmp_path / "replaced.csv"
    merged.write_text(header)
    replaced.write_text(header)
    gaps = tmp_path / "g.csv"
    gaps.write_text("ticker,day,reason\nSPY,2024-01-02,x\n")
    common = dict(
        start=date(2019, 11, 10),
        end=date(2025, 11, 10),
        budget_usd=5.0,
        days_from_gaps=gaps,
        client=client,
        sleep=lambda _delay: None,
    )
    run_bootstrap(["SPY"], artifact_path=merged, overwrite=False, **common)
    run_bootstrap(["SPY"], artifact_path=replaced, overwrite=True, **common)
    kept = _indexed_rows(merged)
    assert set(kept) == {("2024-01-02", "SPY"), ("2024-01-04", "SPY")}
    assert abs(float(kept[("2024-01-02", "SPY")].atm_iv) - 0.2) < 1e-9
    assert kept[("2024-01-02", "SPY")].source == SOURCE
    assert abs(float(kept[("2024-01-04", "SPY")].atm_iv) - 0.15) < 1e-9
    assert kept[("2024-01-04", "SPY")].source == "prior"
    only_new = _indexed_rows(replaced)
    assert set(only_new) == {("2024-01-02", "SPY")}
    assert only_new[("2024-01-02", "SPY")].source == SOURCE


def test_empty_gaps_file_does_not_call_databento(tmp_path, monkeypatch):
    _forbid_real_client(monkeypatch)
    gaps = tmp_path / "g.csv"
    gaps.write_text("ticker,day,reason\n")
    client = FakeHistorical(
        lambda _kwargs: (_ for _ in ()).throw(AssertionError("cost")),
        lambda _kwargs: (_ for _ in ()).throw(AssertionError("download")),
    )
    artifact = tmp_path / "missing.csv"
    out = run_bootstrap(
        ["SPY"],
        start=date(2019, 11, 10),
        end=date(2025, 11, 10),
        budget_usd=1.0,
        artifact_path=artifact,
        days_from_gaps=gaps,
        client=client,
    )
    assert out.empty
    assert not artifact.exists()
    assert client.cost_calls == []


def test_cli_forwards_days_from_gaps_and_skip_existing(monkeypatch, tmp_path):
    mod = _load_runner()
    seen: list[dict] = []
    monkeypatch.setattr(mod, "run_bootstrap", lambda *_args, **kwargs: seen.append(kwargs))
    gaps = tmp_path / "g.csv"
    have = tmp_path / "have.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_databento_iv_bootstrap.py",
            "--tickers",
            "SPY",
            "--start",
            "2024-01-02",
            "--end",
            "2024-01-05",
            "--days-from-gaps",
            str(gaps),
            "--skip-existing",
            str(have),
        ],
    )
    mod.main()
    assert seen[0]["days_from_gaps"] == gaps
    assert seen[0]["skip_existing"] == have
    assert seen[0]["overwrite"] is False


def test_cli_cost_only_gaps_does_not_download(monkeypatch, tmp_path, capsys):
    mod = _load_runner()

    def boom(*_args, **_kwargs):
        raise AssertionError("download")

    monkeypatch.setattr(mod, "run_bootstrap", boom)
    monkeypatch.setattr(mod, "run_cost_estimate", boom)
    gaps = tmp_path / "g.csv"
    gaps.write_text("ticker,day,reason\nSPY,2024-01-02,x\nQQQ,2024-01-03,y\n")
    have = tmp_path / "have.csv"
    have.write_text("as_of_date,ticker,atm_iv\n2024-01-02,SPY,0.2\n")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_databento_iv_bootstrap.py",
            "--cost-only",
            "--days-from-gaps",
            str(gaps),
            "--skip-existing",
            str(have),
            "--budget",
            "125",
        ],
    )
    mod.main()
    out = capsys.readouterr().out
    assert "1 ticker-days" in out
    assert "1 already had atm_iv" in out
    assert "estimate" in out
