"""Failed rebalance windows are excluded from metrics, not booked as 0%."""

from __future__ import annotations

import subprocess
import sys

import pandas as pd
import pytest

from backtest_engine import run_historical_backtest
from modules.research_card import (
    build_card_envelope,
    n_error_windows_from_card,
    render_report_markdown,
    write_json,
)
from modules.walkforward_metrics import exclude_error_windows, summarize_period_returns
from run_walkforward_backtest import run_walkforward_backtest

_MISSING = object()


def _panel() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dates = pd.to_datetime(["2020-01-31", "2020-02-29", "2020-03-31", "2020-04-30"])
    # Values stay below 1 so the walk-forward treats the frame as returns.
    prices = pd.DataFrame(
        {
            "AAA": [0.0, 0.10, -0.25, 0.20],
            "VOO": [0.0, 0.01, 0.01, 0.01],
            "JEPI": [0.0, 0.01, 0.01, 0.01],
            "VGT": [0.0, 0.01, 0.01, 0.01],
        },
        index=dates,
    )
    factors = pd.DataFrame({"Mkt-RF": [0.01, 0.01, 0.01, 0.01]}, index=dates)
    macro = pd.DataFrame({"vix": [15.0, 16.0, 17.0, 18.0]}, index=dates)
    return prices, factors, macro


def _patch_models(monkeypatch, module_name: str, *, score):
    module = sys.modules[module_name]
    monkeypatch.setattr(module, "run_kalman_filter_regressions", lambda *_a, **_k: {})
    monkeypatch.setattr(module, "generate_factor_forecasts", lambda *_a, **_k: {})
    monkeypatch.setattr(module, "score_and_rank_funds", score)
    monkeypatch.setattr(module, "universe_asof", lambda *_a, **_k: ["AAA"])


def _score_that_fails_once():
    calls = {"n": 0}

    def fake_score(*_a, **_k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("score failed on purpose")
        return (
            pd.DataFrame({"Ticker": ["AAA"], "Target_Weight": [1.0]}),
            pd.DataFrame(),
            pd.DataFrame(),
        )

    return calls, fake_score


def _assert_middle_window_excluded(history: pd.DataFrame, ret_col: str) -> None:
    assert list(history["Status"]) == ["ok", "error", "ok"]
    bad = history.iloc[1]
    assert bad["Error"] == "score failed on purpose"
    assert pd.isna(bad[ret_col])
    assert bad[ret_col] != 0.0
    assert pd.isna(bad["Turnover"])

    # Same book both times. Keeping the pre-error weights would make the
    # third turnover 0. Clearing prev_weights makes it a fresh investment.
    assert history.iloc[0]["Turnover"] == pytest.approx(0.5)
    assert history.iloc[2]["Turnover"] == pytest.approx(0.5)

    kept = exclude_error_windows(history)
    assert list(kept["Status"]) == ["ok", "ok"]
    clean = summarize_period_returns(
        kept[ret_col],
        initial_capital=10_000.0,
        risk_free_rate=0.0,
        periods_per_year=12.0,
    )
    flattered = summarize_period_returns(
        history[ret_col].fillna(0.0),
        initial_capital=10_000.0,
        risk_free_rate=0.0,
        periods_per_year=12.0,
    )
    assert clean["n_periods"] == 2
    assert flattered["n_periods"] == 3
    assert clean["total_return"] == pytest.approx((1.10 * 1.20) - 1.0)
    assert clean["sharpe"] == pytest.approx(
        summarize_period_returns(
            pd.Series([0.10, 0.20]),
            initial_capital=10_000.0,
            risk_free_rate=0.0,
            periods_per_year=12.0,
        )["sharpe"]
    )
    assert clean["sharpe"] != pytest.approx(flattered["sharpe"])


def test_nan_period_return_is_not_counted_as_zero():
    raw = pd.Series([0.10, float("nan"), 0.20])
    bench = pd.Series([0.01, 0.50, 0.01])
    got = summarize_period_returns(
        raw,
        initial_capital=1.0,
        risk_free_rate=0.0,
        periods_per_year=12.0,
        benchmark_returns=bench,
    )
    clean = summarize_period_returns(
        pd.Series([0.10, 0.20]),
        initial_capital=1.0,
        risk_free_rate=0.0,
        periods_per_year=12.0,
        benchmark_returns=pd.Series([0.01, 0.01]),
    )
    zeroed = summarize_period_returns(
        raw.fillna(0.0),
        initial_capital=1.0,
        risk_free_rate=0.0,
        periods_per_year=12.0,
        benchmark_returns=bench,
    )
    assert got["n_periods"] == 2
    assert got["sharpe"] == pytest.approx(clean["sharpe"])
    assert got["hit_rate_vs_benchmark"] == pytest.approx(1.0)
    assert got["sharpe"] != pytest.approx(zeroed["sharpe"])
    assert zeroed["hit_rate_vs_benchmark"] == pytest.approx(2.0 / 3.0)


def test_engine_excludes_window_when_score_and_rank_funds_raises(monkeypatch):
    calls, fake_score = _score_that_fails_once()
    _patch_models(monkeypatch, "backtest_engine", score=fake_score)
    prices, factors, macro = _panel()
    history = run_historical_backtest(
        "2020-01-31",
        "2020-04-30",
        prices,
        factors,
        macro,
        initial_capital=10_000.0,
        rebalance_step_months=1,
        cost_bps_one_way=0.0,
    )
    assert calls["n"] == 3
    _assert_middle_window_excluded(history, "Strategy_Return_1M")
    # Wealth skips the failed window instead of multiplying by 1+0.
    assert history.iloc[1]["Strategy_Value"] == pytest.approx(11_000.0)
    assert history.iloc[2]["Strategy_Value"] == pytest.approx(13_200.0)


def test_empty_score_is_cash_not_an_error_window(monkeypatch):
    def empty_score(*_a, **_k):
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    _patch_models(monkeypatch, "backtest_engine", score=empty_score)
    prices, factors, macro = _panel()
    history = run_historical_backtest(
        "2020-01-31",
        "2020-04-30",
        prices,
        factors,
        macro,
        rebalance_step_months=1,
        cost_bps_one_way=0.0,
    )
    assert list(history["Status"]) == ["ok", "ok", "ok"]
    assert history["Strategy_Return_1M"].eq(0.0).all()
    assert history["Error"].eq("").all()


def _alfred_cache_frame() -> pd.DataFrame:
    """Non-empty vintages so HOLD_OUT / FULL still exercise fail-on-error."""
    frame = pd.DataFrame(
        {
            "series_id": ["CPIAUCSL"],
            "date": [pd.Timestamp("2019-12-01")],
            "realtime_start": [pd.Timestamp("2020-01-14")],
            "realtime_end": ["9999-12-31"],
            "value": [100.0],
        }
    )
    frame.attrs["macro_vintage_source"] = "alfred_cache"
    return frame


def _run_walkforward(monkeypatch, *, period_id: str, fail_on_error=_MISSING):
    calls, fake_score = _score_that_fails_once()
    _patch_models(monkeypatch, "run_walkforward_backtest", score=fake_score)
    monkeypatch.setattr(
        "run_walkforward_backtest.fetch_all_data",
        lambda *_a, **_k: _panel(),
    )
    monkeypatch.setattr(
        "run_walkforward_backtest.fetch_macro_vintages",
        lambda *_a, **_k: _alfred_cache_frame(),
    )
    kwargs = dict(
        start_date="2020-01-31",
        end_date="2020-04-30",
        initial_capital=10_000.0,
        rebalance_step_months=1,
        risk_free_rate=0.0,
        cost_bps_one_way=0.0,
        period_id=period_id,
        universe=["AAA"],
        exit_rule="calendar_3m",
    )
    if fail_on_error is not _MISSING:
        kwargs["fail_on_error"] = fail_on_error
    return calls, run_walkforward_backtest(**kwargs)


def test_walkforward_excludes_window_when_score_and_rank_funds_raises(monkeypatch):
    calls, results = _run_walkforward(
        monkeypatch, period_id="COVID", fail_on_error=False
    )
    assert calls["n"] == 3
    ret_col = "Strategy_Return_1M"
    _assert_middle_window_excluded(results, ret_col)
    summary = results.attrs["strategy_summary"]
    assert summary["n_error_windows"] == 1
    assert summary["n_windows"] == 3
    assert summary["n_periods"] == 2
    assert results.attrs["n_error_windows"] == 1
    assert summary["sharpe"] == pytest.approx(
        summarize_period_returns(
            results.loc[results["Status"] != "error", ret_col],
            initial_capital=10_000.0,
            risk_free_rate=0.0,
            periods_per_year=12.0,
        )["sharpe"]
    )
    flattered = summarize_period_returns(
        results[ret_col].fillna(0.0),
        initial_capital=10_000.0,
        risk_free_rate=0.0,
        periods_per_year=12.0,
    )
    assert summary["sharpe"] != pytest.approx(flattered["sharpe"])
    assert summary["avg_turnover"] == pytest.approx(0.5)


@pytest.mark.parametrize("period_id", ["FULL", "HOLD_OUT"])
def test_fail_on_error_defaults_on_for_report_periods(monkeypatch, period_id):
    with pytest.raises(SystemExit, match="fail-on-error"):
        _run_walkforward(monkeypatch, period_id=period_id)


def test_fail_on_error_can_be_turned_off_for_full(monkeypatch):
    _calls, results = _run_walkforward(
        monkeypatch, period_id="FULL", fail_on_error=False
    )
    assert results.attrs["n_error_windows"] == 1
    assert results.attrs["strategy_summary"]["n_periods"] == 2


def test_report_renders_n_error_windows(tmp_path, capsys):
    card = build_card_envelope(
        [
            {
                "period_id": "FULL",
                "label": "Headline",
                "start": "2019-01-31",
                "end": "2024-06-30",
                "n_error_windows": 2,
                "etf": {
                    "total_return": 0.1,
                    "sharpe": 0.4,
                    "avg_turnover": 0.2,
                    "n_error_windows": 2,
                },
                "options": {"status": "uncovered", "total_return": 0.0, "n_trades": 0},
                "combined": {
                    "total_return": 0.1,
                    "sharpe": 0.4,
                    "max_drawdown": -0.05,
                    "hit_rate_vs_benchmark": 0.5,
                },
                "benchmarks": {},
            }
        ]
    )
    assert n_error_windows_from_card(card) == 2
    md = render_report_markdown(card)
    assert "n_error_windows: 2" in md
    assert "n_error_windows=2" in md
    assert "excluded from metrics" in md

    matrix = tmp_path / "period_matrix.json"
    out = tmp_path / "WALKFORWARD_REPORT.md"
    write_json(matrix, card)
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/render_walkforward_report.py",
            "--matrix",
            str(matrix),
            "--out",
            str(out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "n_error_windows=2" in proc.stdout
    assert "n_error_windows: 2" in out.read_text()
    assert capsys.readouterr().out == ""
