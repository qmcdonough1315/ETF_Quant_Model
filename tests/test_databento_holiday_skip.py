"""Holiday sessions must not reach Databento get_cost. No network."""

from __future__ import annotations

from datetime import date
from unittest.mock import patch

from modules.databento_iv_bootstrap import (
    bootstrap_eod_backwards,
    bootstrap_symbol_eod,
    spot_on_day,
    tickers_with_spot,
)
from modules.thetadata_iv_bootstrap import AtmIvRow


def _row(ticker: str, day: date, spot: float) -> AtmIvRow:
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


def test_spot_on_day_rejects_missing_and_non_positive():
    spots = {
        date(2024, 1, 12): 100.5,
        date(2024, 1, 15): float("nan"),
        date(2024, 1, 16): 0.0,
        date(2024, 1, 17): -1.0,
    }
    assert spot_on_day(spots, date(2024, 1, 12)) == 100.5
    assert spot_on_day(spots, date(2024, 1, 15)) is None
    assert spot_on_day(spots, date(2024, 1, 16)) is None
    assert spot_on_day(spots, date(2024, 1, 17)) is None
    assert spot_on_day(spots, date(2024, 1, 18)) is None
    # 2024-01-15 is MLK Day. A missing close drops that ticker before get_cost.
    kept = tickers_with_spot(
        date(2024, 1, 12),
        ["QQQ", "SPY", "IWM"],
        {
            "QQQ": {date(2024, 1, 12): 200.0},
            "SPY": {},
            "IWM": {date(2024, 1, 12): 50.0},
        },
    )
    assert kept == ["QQQ", "IWM"]


def test_symbol_eod_skips_holiday_before_cost():
    """2024-01-15 is a Monday holiday. Weekdays are the 12th, 15th, and 16th."""
    start, end = date(2024, 1, 12), date(2024, 1, 16)
    holiday = date(2024, 1, 15)
    spots = {date(2024, 1, 12): 100.0, date(2024, 1, 16): 101.0}
    costed: list[tuple[str, date]] = []
    pulled: list[date] = []

    def fake_cost(*, schema, symbols, start, end, stype_in="parent", api_key=None):
        costed.append((symbols[0], start.date()))
        return 0.25

    def fake_atm(ticker, day, spot, api_key=None, **_pricing):
        pulled.append(day)
        return _row(ticker, day, spot)

    budget = [10.0]
    with patch(
        "modules.databento_iv_bootstrap.spot_from_yfinance",
        return_value=spots,
    ), patch(
        "modules.databento_iv_bootstrap.get_cost_usd", side_effect=fake_cost
    ), patch(
        "modules.databento_iv_bootstrap._atm_row_for_day", side_effect=fake_atm
    ):
        rows = bootstrap_symbol_eod(
            "SPY", start, end, budget_remaining=budget, pause_every=0
        )

    assert costed == [("SPY.OPT", date(2024, 1, 12)), ("SPY.OPT", date(2024, 1, 16))]
    assert holiday not in [day for _sym, day in costed]
    assert pulled == [date(2024, 1, 12), date(2024, 1, 16)]
    assert len(rows) == 2
    assert abs(budget[0] - 9.5) < 1e-9


def test_backwards_skips_holiday_and_ticker_without_spot_before_cost():
    start, end = date(2024, 1, 12), date(2024, 1, 16)
    holiday = date(2024, 1, 15)
    spots = {
        "SPY": {date(2024, 1, 12): 100.0, date(2024, 1, 16): 101.0},
        # QQQ did not print on the 16th; the 15th is a holiday for both.
        "QQQ": {date(2024, 1, 12): 200.0},
    }
    costed: list[tuple[str, date]] = []
    pulled: list[tuple[str, date]] = []

    def fake_cost(*, schema, symbols, start, end, stype_in="parent", api_key=None):
        costed.append((symbols[0], start.date()))
        return 0.25

    def fake_atm(ticker, day, spot, api_key=None, **_pricing):
        pulled.append((ticker, day))
        return _row(ticker, day, spot)

    budget = [10.0]
    with patch(
        "modules.databento_iv_bootstrap.spot_from_yfinance",
        side_effect=lambda t, *a, **k: spots[t],
    ), patch(
        "modules.databento_iv_bootstrap.get_cost_usd", side_effect=fake_cost
    ), patch(
        "modules.databento_iv_bootstrap._atm_row_for_day", side_effect=fake_atm
    ):
        rows = bootstrap_eod_backwards(
            ["SPY", "QQQ"], start, end, budget_remaining=budget, pause_every=0
        )

    assert costed == [
        ("SPY.OPT", date(2024, 1, 16)),
        ("SPY.OPT", date(2024, 1, 12)),
        ("QQQ.OPT", date(2024, 1, 12)),
    ]
    assert holiday not in [day for _sym, day in costed]
    assert ("QQQ.OPT", date(2024, 1, 16)) not in costed
    assert pulled == [
        ("SPY", date(2024, 1, 16)),
        ("SPY", date(2024, 1, 12)),
        ("QQQ", date(2024, 1, 12)),
    ]
    assert len(rows) == 3
    assert abs(budget[0] - 9.25) < 1e-9
