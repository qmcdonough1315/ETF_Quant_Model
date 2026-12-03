"""Options sleeve daily MTM wealth path and pack metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from modules.options_mtm import build_options_wealth_series, summarize_options_mtm
from modules.research_card import options_pnl_to_period_returns
from modules.walkforward_metrics import (
    daily_returns_from_wealth,
    max_drawdown_from_wealth,
    max_drawdown_from_returns,
)


def _synthetic_iv_history(ticker: str, days: pd.DatetimeIndex, iv: float = 0.25) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ticker": ticker,
            "as_of_date": days,
            "atm_iv": iv,
            "source": "test",
            "iv_pricing": "r0q0",
        }
    )


def test_open_trade_path_has_nonzero_mdd():
    """Daily marks on an open loser produce drawdown; 3M exit buckets do not."""
    entry = pd.Timestamp("2020-03-02")
    exit = pd.Timestamp("2020-03-20")
    days = pd.bdate_range(entry, exit)
    spot = 100.0 * (1.0 - np.linspace(0, 0.12, len(days)))
    prices = pd.DataFrame({"SPY": spot}, index=days)
    iv = _synthetic_iv_history("SPY", days, iv=0.30)

    trades = pd.DataFrame(
        [
            {
                "entry_date": entry,
                "exit_date": exit,
                "ticker": "SPY",
                "structure": "bull_put_spread",
                "credit": 1.20,
                "width": 5.0,
                "qty": 2,
                "pnl_usd": -800.0,
                "entry_spot": 100.0,
                "short_delta": 0.25,
            }
        ]
    )
    book = 50_000.0
    wealth = build_options_wealth_series(
        trades, prices, iv, start=entry, end=exit, initial_capital=book
    )
    assert len(wealth) > 5
    mdd = max_drawdown_from_wealth(wealth)
    assert mdd < -0.001

    sparse_rets = options_pnl_to_period_returns(
        trades,
        ["2020-01", "2020-04"],
        [("2020-02", "2020-04"), ("2020-05", "2020-07")],
        options_book_usd=book,
    )
    mdd_sparse = max_drawdown_from_returns(sparse_rets, initial_capital=1.0)
    assert mdd_sparse == 0.0


def test_mtm_sharpe_not_absurd_on_daily_wealth():
    """Acceptance: daily MTM Sharpe stays in a sane band (not sparse-bucket ~16)."""
    book = 50_000.0
    days = pd.bdate_range("2020-01-02", "2020-12-30")
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 0.002, len(days))
    wealth = pd.Series(book * np.cumprod(1.0 + noise), index=days, dtype=float)
    mtm = summarize_options_mtm(wealth, initial_capital=book, fallback_annual_rf=0.03)
    assert mtm["n_observations"] > 100
    assert mtm["return_frequency"] == "daily"
    assert abs(mtm["sharpe_mtm"]) < 16.0
    assert mtm["risk_free_source_mtm"] in ("ken_french", "mixed", "flat_fallback")


def test_daily_returns_and_mdd_helpers():
    wealth = pd.Series([100.0, 102.0, 98.0, 101.0])
    rets = daily_returns_from_wealth(wealth)
    assert len(rets) == 3
    assert max_drawdown_from_wealth(wealth) == pytest.approx(98.0 / 102.0 - 1.0)