"""VIX book-mix allocator knots and no-force-sell behavior."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from modules.research_allocator import (
    advance_options_weight_realized,
    blend_period_returns_dynamic,
    build_window_mix_series,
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


def test_no_force_sell_lags_increasing_target() -> None:
    prev = 0.10
    t_high = 0.50
    assert advance_options_weight_realized(t_high, prev) == pytest.approx(0.10)


def test_no_force_sell_stays_overweight_when_vix_falls() -> None:
    prev = 0.50
    t_low = 0.10
    assert advance_options_weight_realized(t_low, prev) == pytest.approx(0.50)


def test_build_window_mix_series_raises_target_vix_flat_realized() -> None:
    vix = pd.Series(
        {pd.Period("2020-01", freq="M"): 22.0, pd.Period("2020-02", freq="M"): 28.0},
    )
    rows, final = build_window_mix_series(["2020-02", "2020-03"], vix)
    assert rows[0]["options_weight_target"] == pytest.approx(0.30)
    assert rows[1]["options_weight_target"] == pytest.approx(0.40)
    assert rows[0]["options_weight_realized"] == pytest.approx(0.30)
    # VIX 28 → target 0.40 but cannot rise from 0.30 without selling ETF
    assert rows[1]["options_weight_realized"] == pytest.approx(0.30)
    assert final == pytest.approx(0.30)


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