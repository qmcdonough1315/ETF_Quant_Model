"""VIX book-mix allocator: ETF residual capacity + options step-up/down."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from modules.research_allocator import (
    advance_options_weight_realized,
    blend_period_returns_dynamic,
    build_window_mix_series,
    mix_summary_stats,
    mix_weights_for_window,
    options_weight_target_from_vix,
)


@pytest.mark.parametrize(
    "vix,expected",
    [
        (10.0, 0.10),
        (18.0, 0.10),
        (19.0, 0.15),
        (20.0, 0.20),
        (22.0, 0.30),
        (24.0, 0.40),
        (26.0, 0.50),
        (28.0, 0.40),
        (30.0, 0.30),
        (32.0, 0.10),
        (50.0, 0.10),
    ],
)
def test_vix_knot_schedule(vix: float, expected: float) -> None:
    assert options_weight_target_from_vix(vix) == pytest.approx(expected)


def test_options_steps_up_from_etf_at_rebalance() -> None:
    prev = 0.10
    t_high = 0.50
    assert advance_options_weight_realized(t_high, prev) == pytest.approx(0.50)


def test_options_steps_down_when_target_falls() -> None:
    prev = 0.50
    t_low = 0.10
    assert advance_options_weight_realized(t_low, prev) == pytest.approx(0.10)


def test_low_vix_mix_is_ninety_ten_fully_invested() -> None:
    w = mix_weights_for_window(0.10, 0.10)
    assert w["etf_weight_realized"] == pytest.approx(0.90)
    assert w["options_weight_realized"] == pytest.approx(0.10)
    assert w["cash_weight_realized"] == pytest.approx(0.0)
    assert w["etf_weight_realized"] + w["options_weight_realized"] == pytest.approx(1.0)


def test_allocation_sums_to_one_no_idle_cash() -> None:
    for o in (0.10, 0.285, 0.50):
        w = mix_weights_for_window(o, o)
        assert w["etf_weight_realized"] + w["options_weight_realized"] + w[
            "cash_weight_realized"
        ] == pytest.approx(1.0)
        assert w["cash_weight_realized"] == pytest.approx(0.0)
        assert w["etf_weight_realized"] == pytest.approx(1.0 - o)


def test_build_window_mix_series_tracks_rising_and_falling_target() -> None:
    vix = pd.Series(
        {
            pd.Period("2020-01", freq="M"): 22.0,
            pd.Period("2020-02", freq="M"): 28.0,
            pd.Period("2020-03", freq="M"): 18.0,
        },
    )
    rows, final = build_window_mix_series(["2020-02", "2020-03", "2020-04"], vix)
    assert rows[0]["options_weight_target"] == pytest.approx(0.30)
    assert rows[1]["options_weight_target"] == pytest.approx(0.40)
    assert rows[2]["options_weight_target"] == pytest.approx(0.10)
    # Rebalance windows fund step-up from ETF and step-down back to ETF.
    assert rows[0]["options_weight_realized"] == pytest.approx(0.30)
    assert rows[1]["options_weight_realized"] == pytest.approx(0.40)
    assert rows[2]["options_weight_realized"] == pytest.approx(0.10)
    assert rows[2]["etf_weight_realized"] == pytest.approx(0.90)
    assert rows[2]["cash_weight_realized"] == pytest.approx(0.0)
    assert final == pytest.approx(0.10)


def test_mix_summary_fully_invested_metric() -> None:
    rows = [
        mix_weights_for_window(0.10, 0.10),
        mix_weights_for_window(0.20, 0.20),
    ]
    stats = mix_summary_stats(rows)
    assert stats["avg_pct_invested"] == pytest.approx(1.0)
    assert stats["pct_time_fully_invested"] == pytest.approx(1.0)
    assert stats["cash_weight_realized_mean"] == pytest.approx(0.0)


def test_blend_dynamic_includes_rf_stub_on_cash_weight() -> None:
    etf = pd.Series([0.10], index=[0])
    opt = pd.Series([0.00], index=[0])
    mix = [
        {
            "etf_weight_realized": 0.50,
            "options_weight_realized": 0.30,
            "cash_weight_realized": 0.20,
        }
    ]
    out = blend_period_returns_dynamic(etf, opt, mix, rf_per_period=0.01)
    assert out.iloc[0] == pytest.approx(0.50 * 0.10 + 0.30 * 0.0 + 0.20 * 0.01)


def test_period_row_emits_target_realized_arrays() -> None:
    pack_path = Path(__file__).resolve().parents[1] / "scripts" / "run_walkforward_period_pack.py"
    spec = importlib.util.spec_from_file_location("run_walkforward_period_pack", pack_path)
    pack = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(pack)

    vix = pd.Series(
        {
            pd.Period("2019-12", freq="M"): 24.0,
            pd.Period("2020-01", freq="M"): 26.0,
            pd.Period("2020-04", freq="M"): 22.0,
        },
    )
    rets = [0.10, 0.05]
    results_df = pd.DataFrame(
        {
            "Rebalance_Date": ["2020-01", "2020-04"],
            "Holding_Start": ["2020-02", "2020-05"],
            "Holding_End": ["2020-04", "2020-07"],
            "Strategy_Return_3M": rets,
            "VOO_JEPI_50_50_Return_3M": [0.08, 0.04],
            "Period_RF": [0.01, 0.01],
        }
    )
    results_df.attrs.update(
        {
            "horizon_label": "3M",
            "periods_per_year": 4.0,
            "risk_free_rate": 0.03,
            "risk_free_source": "ken_french",
            "strategy_summary": {"sharpe": 1.0},
            "benchmark_summaries": {},
            "start_date": "2020-01-31",
            "end_date": "2020-12-31",
            "coverage": 1.0,
        }
    )
    trades = pd.DataFrame(
        {"exit_date": ["2020-03-15"], "pnl_usd": [1000.0]},
    )
    from modules.research_card import research_assumptions

    row = pack._period_row_from_etf(
        "COVID",
        results_df,
        options_status="ok",
        options_trades=trades,
        options_meta={"n_trades": 1},
        assumptions=research_assumptions(),
        vix_monthly=vix,
    )
    comb = row["combined"]
    assert "options_weight_target" in comb
    assert "options_weight_realized" in comb
    assert len(comb["options_weight_target"]) == 2
    # Holding 2020-02 → lagged month 2020-01 (VIX 26 → 50% options target).
    assert comb["options_weight_target"][0] == pytest.approx(0.50)
    assert comb["options_weight_target"][1] == pytest.approx(0.30)
    # ETF residual: 50/50 then 70/30, not sticky 50% ETF + cash.
    assert comb["etf_weight_realized"][0] == pytest.approx(0.50)
    assert comb["etf_weight_realized"][1] == pytest.approx(0.70)
    assert comb["cash_weight_realized"][0] == pytest.approx(0.0)
    assert comb["pct_time_fully_invested"] == pytest.approx(1.0)
