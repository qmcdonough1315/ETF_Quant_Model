"""Unit tests for weighted vs equal-weight period returns and cost hook."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from modules.backtest_returns import (
    compounded_ticker_returns,
    equity_rebalance_cost,
    net_period_return,
    one_way_turnover,
    portfolio_period_detail,
    portfolio_period_return,
)


def test_weighted_return_differs_from_equal_weight_mean():
    # Two months, two names: A flat then +10%, B +10% then flat → both compound +10%.
    # Unequal weights must still differ once compounded paths diverge.
    period = pd.DataFrame(
        {
            "AAA": [0.00, 0.20],  # compound 20%
            "BBB": [0.10, 0.00],  # compound 10%
        }
    )
    weights = pd.Series({"AAA": 0.8, "BBB": 0.2})
    weighted = portfolio_period_return(period, weights, equal_weight=False)
    equal = portfolio_period_return(period, weights, equal_weight=True)
    assert abs(weighted - (0.8 * 0.20 + 0.2 * 0.10)) < 1e-12
    assert abs(equal - 0.15) < 1e-12
    assert abs(weighted - equal) > 1e-9


def test_equal_weight_flag_ignores_production_weights():
    period = pd.DataFrame({"AAA": [0.1], "BBB": [-0.1]})
    weights = {"AAA": 0.99, "BBB": 0.01}
    assert abs(portfolio_period_return(period, weights, equal_weight=True) - 0.0) < 1e-12


def test_turnover_and_cost_from_cash():
    w = {"AAA": 0.6, "BBB": 0.4}
    # From cash: one-way turnover = 0.5; traded fraction = 1.0
    assert abs(one_way_turnover(w, None) - 0.5) < 1e-12
    assert abs(equity_rebalance_cost(w, None, one_way_bps=10.0) - 0.001) < 1e-12


def test_missing_month_is_nan_not_a_skipped_zero():
    # skipna=True would drop the gap and compound the observed month only (+10%).
    period = pd.DataFrame({"AAA": [0.10, np.nan]})
    got = compounded_ticker_returns(period)
    assert pd.isna(got["AAA"])
    skipped = float((1.0 + period["AAA"].astype(float)).prod(skipna=True) - 1.0)
    assert skipped == pytest.approx(0.10)


def test_held_weight_with_missing_month_stays_cash():
    period = pd.DataFrame(
        {
            "AAA": [0.10, np.nan],
            "BBB": [0.10, 0.10],  # compounds to 21%
        }
    )
    weights = {"AAA": 0.25, "BBB": 0.75}
    detail = portfolio_period_detail(period, weights)
    assert detail.gross_return == pytest.approx(0.75 * 0.21)
    assert detail.warnings == ("missing month treated as cash: AAA",)
    # Renormalizing onto BBB, or treating the gap as 0% and keeping AAA's +10%,
    # would both be a different number. The weight stays cash for the window.
    assert portfolio_period_return(period, weights) == pytest.approx(detail.gross_return)
    assert detail.gross_return != pytest.approx(0.21)
    assert detail.gross_return != pytest.approx(0.25 * 0.10 + 0.75 * 0.21)


def test_equal_weight_missing_month_is_cash_not_renormalized():
    period = pd.DataFrame(
        {
            "BBB": [np.nan, 0.02],
            "AAA": [0.10, np.nan],
            "CCC": [0.05, 0.05],
        }
    )
    detail = portfolio_period_detail(period, equal_weight=True)
    ccc = (1.05 * 1.05) - 1.0
    assert detail.gross_return == pytest.approx(ccc / 3.0)
    assert detail.warnings == ("missing month treated as cash: AAA, BBB",)


def test_omitted_column_is_not_a_missing_month():
    # Benchmark blends drop a ticker that was never in the panel and renormalize.
    period = pd.DataFrame({"BBB": [0.10, 0.10]})
    detail = portfolio_period_detail(period, {"AAA": 0.5, "BBB": 0.5})
    assert detail.warnings == ()
    assert detail.gross_return == pytest.approx(0.21)


def test_net_period_return_subtracts_cost():
    w_new = {"AAA": 1.0}
    net, cost, turn = net_period_return(0.05, w_new, None, one_way_bps=10.0)
    assert abs(cost - 0.001) < 1e-12
    assert abs(net - 0.049) < 1e-12
    assert abs(turn - 0.5) < 1e-12
