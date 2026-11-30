"""Trailing dividend yield. yfinance is replaced; no socket is opened."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from modules.dividend_yield import (
    clear_dividend_cache,
    resolve_dividend_yield,
    trailing_dividend_yield,
)


@pytest.fixture(autouse=True)
def _fresh_cache():
    clear_dividend_cache()
    yield
    clear_dividend_cache()


def _series(pairs, tz=True):
    idx = pd.to_datetime([day.isoformat() for day, _amt in pairs])
    if tz:
        idx = idx.tz_localize("America/New_York")
    return pd.Series([amt for _day, amt in pairs], index=idx)


DIVIDENDS = (
    (date(2023, 2, 27), 4.0),
    (date(2023, 2, 28), 3.0),
    (date(2023, 6, 13), 8.0),
    (date(2023, 6, 14), 1.0),
    (date(2023, 9, 15), 1.5),
    (date(2023, 12, 15), 1.5),
    (date(2024, 3, 15), 1.6),
    (date(2024, 6, 14), 0.4),
    (date(2024, 6, 15), 9.0),
)
CLOSES = (
    (date(2024, 2, 29), 100.0),
    (date(2024, 6, 13), 200.0),
    (date(2024, 6, 14), 250.0),
)


class _Handle:
    calls: list[str] = []
    history_kwargs: list[dict] = []
    dividends_value = None
    raise_on_init = False

    def __init__(self, symbol):
        if type(self).raise_on_init:
            raise RuntimeError("yfinance down")
        type(self).calls.append(symbol)
        self.symbol = symbol

    @property
    def dividends(self):
        value = type(self).dividends_value
        if isinstance(value, BaseException):
            raise value
        return value

    def history(self, **kwargs):
        type(self).history_kwargs.append(kwargs)
        close = _series(CLOSES)
        return pd.DataFrame(
            {"Close": close.to_numpy(), "Adj Close": close.to_numpy() / 2.0},
            index=close.index,
        )


@pytest.fixture
def handle(monkeypatch):
    _Handle.calls = []
    _Handle.history_kwargs = []
    _Handle.dividends_value = _series(DIVIDENDS)
    _Handle.raise_on_init = False
    monkeypatch.setattr("modules.dividend_yield._ticker_factory", _Handle)
    return _Handle


def test_trailing_yield_uses_prior_year_window_and_unadjusted_close(handle):
    as_of = date(2024, 6, 14)
    # 2023-06-14 through 2024-06-14: 1.0 + 1.5 + 1.5 + 1.6 + 0.4 = 6.0
    # 2023-06-13 is before the anniversary. 2024-06-15 is after as_of.
    got = trailing_dividend_yield("spy", as_of)
    assert got == pytest.approx(6.0 / 250.0)
    assert got != pytest.approx(6.0 / 125.0)
    assert got != pytest.approx((6.0 + 9.0) / 250.0)
    assert got != pytest.approx((6.0 + 8.0) / 250.0)
    earlier = trailing_dividend_yield("SPY", date(2024, 6, 13))
    # 2024-06-14 cash is after this session. 2023-06-13 enters the window.
    assert earlier == pytest.approx(13.6 / 200.0)
    assert handle.calls == ["SPY"]
    assert handle.history_kwargs[0]["auto_adjust"] is False


def test_feb29_window_starts_on_feb28(handle):
    # Anniversary of 2024-02-29 is 2023-02-28. 2023-02-27 is out.
    # 2024-03-15 and 2024-06-14 are after this session.
    got = trailing_dividend_yield("SPY", date(2024, 2, 29))
    assert got == pytest.approx(15.0 / 100.0)


def test_missing_close_or_dividend_history_returns_zero(handle, capsys):
    assert trailing_dividend_yield("SPY", date(2024, 7, 1)) == 0.0
    missing_close = capsys.readouterr().out
    assert "no unadjusted close on 2024-07-01" in missing_close
    assert "using 0" in missing_close

    clear_dividend_cache()
    handle.dividends_value = None
    assert trailing_dividend_yield("QQQ", date(2024, 6, 14)) == 0.0
    assert "dividend history is missing" in capsys.readouterr().out

    clear_dividend_cache()
    handle.raise_on_init = True
    assert trailing_dividend_yield("IWM", date(2024, 6, 14)) == 0.0
    failed = capsys.readouterr().out
    assert "unavailable" in failed
    assert "yfinance down" in failed


def test_empty_dividend_history_returns_zero(handle, capsys):
    handle.dividends_value = pd.Series(dtype=float)
    assert trailing_dividend_yield("XLK", date(2024, 6, 14)) == 0.0
    text = capsys.readouterr().out
    assert "dividend history is empty" in text
    assert "using 0" in text


def test_resolve_dividend_yield_rejects_invalid_and_calls_helper():
    assert resolve_dividend_yield("SPY", date(2024, 6, 14), 0.02) == pytest.approx(0.02)
    assert resolve_dividend_yield("SPY", date(2024, 6, 14), -0.01) == 0.0
    assert resolve_dividend_yield("SPY", date(2024, 6, 14), float("nan")) == 0.0
    seen = []

    def fake(ticker, as_of):
        seen.append((ticker, as_of))
        return 0.011

    assert resolve_dividend_yield("qqq", date(2024, 6, 14), fake) == pytest.approx(0.011)
    assert seen == [("QQQ", date(2024, 6, 14))]
