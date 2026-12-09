#!/usr/bin/env python3
"""Network check: download 1 month of yfinance data for config.ETF_POPULATION.

Prints every live-universe ticker that returns no rows. Not collected by pytest
(__test__ = False) and not run in CI — operators run it by hand when validating
Yahoo coverage after universe edits.

Usage:
  PYTHONPATH=. python scripts/check_universe_tickers.py
"""

from __future__ import annotations

import sys
from datetime import date

import pandas as pd
import yfinance as yf

import config

# Operational script: pytest must not collect it as a test module.
__test__ = False


def _close_frame(raw: pd.DataFrame | pd.Series) -> pd.DataFrame:
    if isinstance(raw, pd.Series):
        return raw.to_frame(name="Close")
    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" in raw.columns.get_level_values(0):
            return raw["Close"]
        return raw
    if "Close" in raw.columns:
        return raw[["Close"]]
    return raw


def missing_universe_tickers(
    tickers: list[str] | None = None,
    *,
    start: str | None = None,
) -> list[str]:
    """Return ETF_POPULATION names with no yfinance rows over a 1-month window."""
    names = [
        str(t).strip().upper()
        for t in (tickers if tickers is not None else config.ETF_POPULATION)
        if str(t).strip()
    ]
    if not names:
        return []
    if start is None:
        start = (pd.Timestamp(date.today()) - pd.DateOffset(months=1)).strftime("%Y-%m-%d")
    raw = yf.download(
        names,
        start=start,
        interval="1d",
        auto_adjust=True,
        progress=False,
        group_by="ticker",
        threads=True,
    )
    missing: list[str] = []
    if raw is None or raw.empty:
        return list(names)

    if len(names) == 1:
        frame = _close_frame(raw)
        col = frame.columns[0] if len(frame.columns) else None
        series = frame[col] if col is not None else frame.iloc[:, 0]
        if series.dropna().empty:
            missing.append(names[0])
        return missing

    # group_by=ticker → columns like (TICKER, Close) or a single Close block.
    if isinstance(raw.columns, pd.MultiIndex):
        level0 = set(raw.columns.get_level_values(0))
        for ticker in names:
            if ticker not in level0:
                missing.append(ticker)
                continue
            block = raw[ticker]
            closes = block["Close"] if "Close" in block.columns else block.iloc[:, 0]
            if pd.Series(closes).dropna().empty:
                missing.append(ticker)
    else:
        # Rare single-block multi-ticker shape: require a non-empty Close column.
        closes = raw["Close"] if "Close" in raw.columns else raw
        if isinstance(closes, pd.Series):
            if closes.dropna().empty:
                return list(names)
            return []
        for ticker in names:
            if ticker not in closes.columns:
                missing.append(ticker)
            elif closes[ticker].dropna().empty:
                missing.append(ticker)
    return missing


def main(argv: list[str] | None = None) -> int:
    _ = argv
    print(f"Checking {len(config.ETF_POPULATION)} ETF_POPULATION tickers (1 month)...")
    missing = missing_universe_tickers()
    if not missing:
        print("OK: every live-universe ticker returned yfinance data.")
        return 0
    print("Missing yfinance data:")
    for ticker in missing:
        print(f"  • {ticker}")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
