"""Tickers, FRED series, and thresholds for the weekly sector screen.

Every number the screen's rules use is defined here so an audit only has to
read one file.
"""

from __future__ import annotations

from dataclasses import dataclass

SECTORS: dict[str, str] = {
    "XLB": "Materials",
    "XLC": "Communication Services",
    "XLE": "Energy",
    "XLF": "Financials",
    "XLI": "Industrials",
    "XLK": "Technology",
    "XLP": "Consumer Staples",
    "XLRE": "Real Estate",
    "XLU": "Utilities",
    "XLV": "Health Care",
    "XLY": "Consumer Discretionary",
}

BENCHMARK = "SPY"
EQUAL_WEIGHT = "RSP"
# Copper/gold uses ETF closes: FRED dropped its LBMA gold series and its copper
# price is monthly. CPER holds copper futures; GLD holds bullion.
COPPER = "CPER"
GOLD = "GLD"

DEFENSIVES = ("XLP", "XLU", "XLV")
CYCLICALS = ("XLY", "XLI", "XLF")

WINDOWS_WEEKS = (1, 4, 12)

# A lookback price must be a session at most this many calendar days before the
# target date (covers a holiday next to a weekend).
PRICE_MAX_GAP_DAYS = 5

# Calendar days of daily closes requested before the as-of date: 12 weeks, the
# prior-week 4w RS, and holiday slack.
PRICE_HISTORY_DAYS = 150


@dataclass(frozen=True)
class FredSeries:
    series_id: str
    label: str
    # "bp": changes shown as (now - then) * 100, inputs in percent.
    # "pct": changes shown as now / then - 1.
    change_unit: str
    # Calendar days between an observation date and its appearance on FRED.
    # Only observations dated on or before (as-of - lag) are used, so a backfill
    # with --asof sees what a live run on that date would have seen.
    publication_lag_days: int
    # The latest usable observation may be at most this many days older than
    # (as-of - lag); otherwise the series is marked missing.
    max_stale_days: int


FRED_SERIES: tuple[FredSeries, ...] = (
    FredSeries("T10Y2Y", "2s10s Treasury spread (%)", "bp", 1, 7),
    FredSeries("DFII10", "10y real yield, TIPS (%)", "bp", 1, 7),
    FredSeries("BAMLH0A0HYM2", "HY OAS, ICE BofA (%)", "bp", 1, 7),
    # H.10 broad dollar index is published weekly on Monday for the prior week.
    FredSeries("DTWEXBGS", "Broad trade-weighted dollar index", "pct", 7, 14),
)

HY_OAS_SERIES = "BAMLH0A0HYM2"

# ISM is not on FRED (ISM withdrew it in 2016) and no free, keyless source is
# wired here. It is always reported missing rather than substituted.
ISM_NEW_ORDERS_NOTE = (
    "ISM manufacturing new orders: missing. ISM data left FRED in 2016 and "
    "no free keyless source is wired; no proxy is substituted."
)

HOLDINGS_BREADTH_NOTE = (
    "% of holdings above 50/200 DMA: blank. No free point-in-time holdings "
    "source is wired (SPDR publishes today's holdings only), so the screen "
    "does not compute it rather than use today's constituents for past dates."
)

# Flag rule: a 12w RS within +/- this band counts as "flat".
FLAT_BAND = 0.01
MAX_FLAGS = 3

ROTATING_IN = "rotating in"
ROLLING_OVER = "rolling over"

# Regime: each axis needs at least this many of the four votes available.
MIN_REGIME_VOTES = 3

EXPANSION = "expansion"
SLOWDOWN = "slowdown"
CONTRACTION = "contraction"
RECOVERY = "recovery"
UNDETERMINED = "undetermined"

# Default completed-Friday cutoff in America/New_York. Yahoo's adjusted close
# for the session is settled by then.
CLOSE_SETTLED_HOUR_ET = 18
MARKET_TZ = "America/New_York"


def price_tickers() -> list[str]:
    ordered = list(SECTORS) + [BENCHMARK, EQUAL_WEIGHT, COPPER, GOLD]
    return list(dict.fromkeys(ordered))
