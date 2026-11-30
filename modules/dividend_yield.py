"""Trailing twelve-month cash dividend yield.

``trailing_dividend_yield(ticker, as_of)`` sums yfinance cash dividends whose
ex-date is on or before ``as_of`` and on or after the calendar anniversary
one year earlier, then divides by the unadjusted close on ``as_of``. A
dividend with an ex-date after ``as_of`` is never used.

The dividend series and the unadjusted close history are cached per ticker
for the process. If the close or the dividend history is missing, the yield
is 0 and a line is logged.
"""

from __future__ import annotations

import math
from datetime import date, datetime
from typing import Callable, Optional, Union

import pandas as pd

DividendYield = Union[float, Callable[[str, date], float]]

# ticker -> (ex-date cash amounts, unadjusted closes) or None when the load failed.
_CACHE: dict[str, Optional[tuple[dict[date, float], dict[date, float]]]] = {}


def clear_dividend_cache() -> None:
    """Drop the per-ticker cache. Tests call this between cases."""
    _CACHE.clear()


def _one_year_earlier(day: date) -> date:
    """Calendar anniversary one year before ``day``. Feb 29 steps back to Feb 28."""
    try:
        return day.replace(year=day.year - 1)
    except ValueError:
        return date(day.year - 1, 2, 28)


def _as_day(value) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("America/New_York")
    return ts.date()


def _index_dates(index) -> list[Optional[date]]:
    idx = pd.DatetimeIndex(pd.to_datetime(index))
    if idx.tz is not None:
        idx = idx.tz_convert("America/New_York")
    out: list[Optional[date]] = []
    for ts in idx:
        if pd.isna(ts):
            out.append(None)
        else:
            out.append(pd.Timestamp(ts).date())
    return out


def _ticker_factory(symbol: str):
    """yfinance handle. Tests replace this so the helper never opens a socket."""
    import yfinance as yf

    return yf.Ticker(symbol)


def _load_ticker(ticker: str) -> Optional[tuple[dict[date, float], dict[date, float]]]:
    key = str(ticker).upper()
    if key in _CACHE:
        return _CACHE[key]
    try:
        handle = _ticker_factory(key)
        raw_divs = handle.dividends
        if callable(raw_divs):
            raw_divs = raw_divs()
        hist = handle.history(period="max", interval="1d", auto_adjust=False)
    except Exception as exc:  # noqa: BLE001
        print(f"[dividend-yield] {key}: dividend history unavailable ({exc}); using 0")
        _CACHE[key] = None
        return None
    if isinstance(hist, pd.DataFrame) and isinstance(hist.columns, pd.MultiIndex):
        hist = hist.copy()
        hist.columns = hist.columns.get_level_values(0)
    if hist is None or len(hist) == 0 or not isinstance(hist, pd.DataFrame):
        print(f"[dividend-yield] {key}: unadjusted close history is missing; using 0")
        _CACHE[key] = None
        return None
    close_name = next((c for c in hist.columns if str(c).lower() == "close"), None)
    close = hist[close_name] if close_name is not None else None
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    if close is None or close.dropna().empty:
        print(f"[dividend-yield] {key}: unadjusted close history is missing; using 0")
        _CACHE[key] = None
        return None
    if raw_divs is None:
        print(f"[dividend-yield] {key}: dividend history is missing; using 0")
        _CACHE[key] = None
        return None
    if isinstance(raw_divs, pd.DataFrame):
        if "Dividends" in raw_divs.columns:
            raw_divs = raw_divs["Dividends"]
        elif len(raw_divs.columns):
            raw_divs = raw_divs.iloc[:, 0]
        else:
            raw_divs = pd.Series(dtype=float)
    if not isinstance(raw_divs, pd.Series):
        print(f"[dividend-yield] {key}: dividend history is missing; using 0")
        _CACHE[key] = None
        return None

    closes: dict[date, float] = {}
    for day, px in zip(_index_dates(close.index), close.to_numpy()):
        if day is None or pd.isna(px):
            continue
        try:
            value = float(px)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(value):
            continue
        closes[day] = value
    if not closes:
        print(f"[dividend-yield] {key}: unadjusted close history is missing; using 0")
        _CACHE[key] = None
        return None

    divs: dict[date, float] = {}
    if len(raw_divs):
        for day, amt in zip(_index_dates(raw_divs.index), raw_divs.to_numpy()):
            if day is None or pd.isna(amt):
                continue
            try:
                cash = float(amt)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(cash):
                continue
            divs[day] = divs.get(day, 0.0) + cash
    else:
        print(f"[dividend-yield] {key}: dividend history is empty; using 0")
    _CACHE[key] = (divs, closes)
    return _CACHE[key]


def trailing_dividend_yield(ticker: str, as_of: date) -> float:
    """Cash dividends over the prior 12 months divided by the unadjusted close.

    The window is ``[_one_year_earlier(as_of), as_of]``. Ex-dates after
    ``as_of`` are excluded. Returns 0 when the close on ``as_of`` or the
    dividend history is missing.
    """
    symbol = str(ticker).upper()
    day = _as_day(as_of)
    loaded = _load_ticker(symbol)
    if loaded is None:
        return 0.0
    divs, closes = loaded
    close = closes.get(day)
    if close is None or not (close > 0):
        print(f"[dividend-yield] {symbol}: no unadjusted close on {day.isoformat()}; using 0")
        return 0.0
    start = _one_year_earlier(day)
    total = 0.0
    for ex_date, cash in divs.items():
        if start <= ex_date <= day:
            total += cash
    return total / close


def resolve_dividend_yield(
    ticker: str,
    as_of: date,
    dividend_yield: DividendYield = 0.0,
) -> float:
    """Float yield for one session.

    ``dividend_yield`` may be a constant or ``callable(ticker, as_of)``.
    A missing or invalid result is 0.
    """
    day = _as_day(as_of)
    symbol = str(ticker).upper()
    if callable(dividend_yield):
        try:
            raw = dividend_yield(symbol, day)
        except Exception as exc:  # noqa: BLE001
            print(f"[dividend-yield] {symbol} {day.isoformat()}: {exc}; using 0")
            return 0.0
    else:
        raw = dividend_yield
    try:
        value = float(raw)
    except (TypeError, ValueError):
        print(f"[dividend-yield] {symbol} {day.isoformat()}: invalid yield {raw!r}; using 0")
        return 0.0
    if not math.isfinite(value) or value < 0.0:
        print(f"[dividend-yield] {symbol} {day.isoformat()}: invalid yield {raw!r}; using 0")
        return 0.0
    return value
