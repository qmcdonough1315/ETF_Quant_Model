"""Pure calculations for the weekly sector screen. No I/O.

Conventions
-----------
* ``t`` is the last SPY session on or before the as-of date.
* An n-week lookback is the last session on or before ``t - 7n`` calendar days.
* Return over n weeks: ``p(t) / p(t - n weeks) - 1`` on adjusted closes.
* RS vs SPY over n weeks: ``(1 + r_sector) / (1 + r_SPY) - 1``.
* Ratio change over n weeks: ``ratio(t) / ratio(t - n weeks) - 1``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from sector_screen import universe

# ---------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------


def most_recent_completed_friday(now: datetime | None = None) -> pd.Timestamp:
    """Latest Friday whose close has settled, in America/New_York.

    A Friday counts once the clock passes CLOSE_SETTLED_HOUR_ET on that day.
    """
    tz = ZoneInfo(universe.MARKET_TZ)
    local = datetime.now(tz) if now is None else now.astimezone(tz)
    day = pd.Timestamp(local.date())
    back = (day.weekday() - 4) % 7
    friday = day - pd.Timedelta(days=back)
    if back == 0 and local.time() < time(universe.CLOSE_SETTLED_HOUR_ET):
        friday -= pd.Timedelta(days=7)
    return friday


def close_has_settled(asof: pd.Timestamp, now: datetime | None = None) -> bool:
    tz = ZoneInfo(universe.MARKET_TZ)
    local = datetime.now(tz) if now is None else now.astimezone(tz)
    today = pd.Timestamp(local.date())
    if asof < today:
        return True
    if asof > today:
        return False
    return local.time() >= time(universe.CLOSE_SETTLED_HOUR_ET)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _finite(value) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def value_on_or_before(
    series: pd.Series, when: pd.Timestamp | None, max_gap_days: int
) -> tuple[pd.Timestamp | None, float | None]:
    """Last non-NaN observation on or before ``when``, within ``max_gap_days``."""
    if when is None or series is None or series.empty:
        return None, None
    prior = series.loc[:when].dropna()
    if prior.empty:
        return None, None
    stamp = pd.Timestamp(prior.index[-1])
    if (pd.Timestamp(when) - stamp).days > max_gap_days:
        return None, None
    return stamp, _finite(prior.iloc[-1])


def _ratio_change(now: float | None, then: float | None) -> float | None:
    if now is None or then is None or then <= 0 or now <= 0:
        return None
    return now / then - 1.0


def _relative(r_asset: float | None, r_bench: float | None) -> float | None:
    if r_asset is None or r_bench is None or (1.0 + r_bench) == 0:
        return None
    return (1.0 + r_asset) / (1.0 + r_bench) - 1.0


def last_session(prices: pd.DataFrame, asof: pd.Timestamp) -> pd.Timestamp | None:
    if prices is None or prices.empty or universe.BENCHMARK not in prices.columns:
        return None
    sessions = prices[universe.BENCHMARK].dropna().index
    sessions = sessions[sessions <= asof]
    # A last SPY session more than a week before as-of means the data is stale.
    if len(sessions) == 0 or (asof - sessions.max()).days > universe.PRICE_MAX_GAP_DAYS:
        return None
    return pd.Timestamp(sessions.max())


def lookback_target(t: pd.Timestamp, weeks: int) -> pd.Timestamp:
    return t - pd.Timedelta(days=7 * weeks)


def window_return(series: pd.Series, t: pd.Timestamp, weeks: int) -> float | None:
    _, now = value_on_or_before(series, t, 0)
    _, then = value_on_or_before(series, lookback_target(t, weeks), universe.PRICE_MAX_GAP_DAYS)
    return _ratio_change(now, then)


# ---------------------------------------------------------------------------
# Sector relative strength
# ---------------------------------------------------------------------------


def _group(ticker: str) -> str:
    if ticker in universe.DEFENSIVES:
        return "defensive"
    if ticker in universe.CYCLICALS:
        return "cyclical"
    return "other"


def sector_table(prices: pd.DataFrame, t: pd.Timestamp | None) -> pd.DataFrame:
    """One row per sector with returns, RS vs SPY, and ranks (1 = strongest)."""
    rows = []
    spy = prices[universe.BENCHMARK] if t is not None else pd.Series(dtype="float64")
    prev_t = None
    if t is not None:
        prev_t, _ = value_on_or_before(spy, t - pd.Timedelta(days=7), universe.PRICE_MAX_GAP_DAYS)
    for ticker, name in universe.SECTORS.items():
        row: dict = {"ticker": ticker, "sector": name, "group": _group(ticker)}
        series = prices[ticker] if (t is not None and ticker in prices.columns) else None
        row["close"] = None if series is None else value_on_or_before(series, t, 0)[1]
        for weeks in universe.WINDOWS_WEEKS:
            r = None if series is None else window_return(series, t, weeks)
            r_spy = None if t is None else window_return(spy, t, weeks)
            row[f"ret_{weeks}w"] = r
            row[f"rs_{weeks}w"] = _relative(r, r_spy)
        if series is None or prev_t is None:
            row["rs_4w_prev_week"] = None
        else:
            row["rs_4w_prev_week"] = _relative(
                window_return(series, prev_t, 4), window_return(spy, prev_t, 4)
            )
        rows.append(row)
    table = pd.DataFrame(rows)
    numeric = [c for c in table.columns if c not in ("ticker", "sector", "group")]
    table[numeric] = table[numeric].apply(pd.to_numeric, errors="coerce").astype("float64")
    for weeks in universe.WINDOWS_WEEKS:
        table[f"rank_{weeks}w"] = table[f"rs_{weeks}w"].rank(ascending=False, method="min")
    rank_cols = [f"rank_{w}w" for w in universe.WINDOWS_WEEKS]
    # Composite is the mean of the window ranks; any missing window leaves it blank.
    table["composite_score"] = table[rank_cols].mean(axis=1, skipna=False)
    order = table.sort_values(
        ["composite_score", "rs_12w", "ticker"],
        ascending=[True, False, True],
        na_position="last",
        kind="mergesort",
    ).index
    table = table.loc[order].reset_index(drop=True)
    table["rank"] = np.where(table["composite_score"].notna(), np.arange(1, len(table) + 1), np.nan)
    return table


# ---------------------------------------------------------------------------
# Ratios: defensives/cyclicals, RSP/SPY, copper/gold
# ---------------------------------------------------------------------------


def basket_ratio_series(prices: pd.DataFrame, numerator, denominator) -> pd.Series:
    """Geometric-mean price of ``numerator`` over that of ``denominator``.

    Rows missing any member are dropped. With one ticker per side this is the
    plain price ratio. Its n-week change equals the equal-weight geometric
    mean return of one side relative to the other.
    """
    members = list(numerator) + list(denominator)
    if prices is None or prices.empty or any(m not in prices.columns for m in members):
        return pd.Series(dtype="float64")
    panel = prices[members].dropna()
    panel = panel[(panel > 0).all(axis=1)]
    if panel.empty:
        return pd.Series(dtype="float64")
    logs = np.log(panel)
    out = np.exp(logs[list(numerator)].mean(axis=1) - logs[list(denominator)].mean(axis=1))
    return out.astype("float64")


@dataclass
class RatioMetrics:
    name: str
    definition: str
    level: float | None = None
    changes: dict[int, float | None] = field(default_factory=dict)
    status: str = "ok"


def ratio_metrics(
    name: str, definition: str, series: pd.Series, t: pd.Timestamp | None
) -> RatioMetrics:
    out = RatioMetrics(name=name, definition=definition)
    if t is None or series.empty:
        out.status = "missing"
        out.changes = {w: None for w in universe.WINDOWS_WEEKS}
        return out
    _, out.level = value_on_or_before(series, t, 0)
    out.changes = {w: window_return(series, t, w) for w in universe.WINDOWS_WEEKS}
    if out.level is None:
        out.status = "missing"
    return out


# ---------------------------------------------------------------------------
# Macro (FRED)
# ---------------------------------------------------------------------------


@dataclass
class MacroMetrics:
    series_id: str
    label: str
    change_unit: str
    source: str
    obs_date: pd.Timestamp | None = None
    level: float | None = None
    changes: dict[int, float | None] = field(default_factory=dict)
    status: str = "ok"


def macro_metrics(
    spec: universe.FredSeries, levels: pd.Series, asof: pd.Timestamp, source: str
) -> MacroMetrics:
    """Level and 1/4/12w changes using only prints public by ``asof``."""
    out = MacroMetrics(spec.series_id, spec.label, spec.change_unit, source)
    out.changes = {w: None for w in universe.WINDOWS_WEEKS}
    cutoff = asof - pd.Timedelta(days=spec.publication_lag_days)
    obs_date, level = value_on_or_before(levels, cutoff, spec.max_stale_days)
    if obs_date is None or level is None:
        out.status = "missing"
        return out
    out.obs_date, out.level = obs_date, level
    for weeks in universe.WINDOWS_WEEKS:
        _, then = value_on_or_before(
            levels, lookback_target(obs_date, weeks), spec.max_stale_days
        )
        if then is None:
            continue
        if spec.change_unit == "bp":
            out.changes[weeks] = (level - then) * 100.0
        else:
            out.changes[weeks] = _ratio_change(level, then)
    return out


# ---------------------------------------------------------------------------
# Regime
# ---------------------------------------------------------------------------

REGIME_RULES = """\
Four growth votes. Each is +1 when the input moved in the risk-on direction,
-1 when it moved the other way, 0 when unchanged or missing:
  1. Cyclicals vs defensives: +1 if the defensives/cyclicals ratio fell.
  2. Copper/gold (CPER/GLD): +1 if the ratio rose.
  3. HY OAS: +1 if the spread tightened.
  4. Breadth (RSP/SPY): +1 if the ratio rose.
Trend score = sum of votes on 12-week changes.
Momentum score = sum of votes on 4-week changes.
  trend > 0 and momentum > 0   -> expansion
  trend > 0 and momentum <= 0  -> slowdown
  trend <= 0 and momentum <= 0 -> contraction
  trend <= 0 and momentum > 0  -> recovery
If fewer than 3 of the 4 inputs are available on either axis, the regime is
undetermined. 2s10s, the real yield, and the dollar are shown for context and
do not vote."""


@dataclass
class Vote:
    signal: str
    weeks: int
    value: float | None
    vote: int | None


@dataclass
class Regime:
    label: str
    trend_score: int | None
    momentum_score: int | None
    votes: list[Vote]


def _sign(value: float | None, risk_on_when_up: bool) -> int | None:
    if value is None:
        return None
    if value == 0:
        return 0
    up = value > 0
    return 1 if up == risk_on_when_up else -1


def classify_regime(
    def_cyc: RatioMetrics,
    copper_gold: RatioMetrics,
    hy_oas: MacroMetrics | None,
    breadth: RatioMetrics,
) -> Regime:
    inputs = (
        ("defensives/cyclicals", def_cyc.changes, False),
        ("copper/gold", copper_gold.changes, True),
        ("HY OAS", {} if hy_oas is None else hy_oas.changes, False),
        ("RSP/SPY", breadth.changes, True),
    )
    votes: list[Vote] = []
    scores: dict[int, int | None] = {}
    for weeks in (12, 4):
        axis = [Vote(name, weeks, changes.get(weeks), _sign(changes.get(weeks), up)) for name, changes, up in inputs]
        votes.extend(axis)
        available = [v.vote for v in axis if v.vote is not None]
        scores[weeks] = sum(available) if len(available) >= universe.MIN_REGIME_VOTES else None
    trend, momentum = scores[12], scores[4]
    if trend is None or momentum is None:
        label = universe.UNDETERMINED
    elif trend > 0:
        label = universe.EXPANSION if momentum > 0 else universe.SLOWDOWN
    else:
        label = universe.RECOVERY if momentum > 0 else universe.CONTRACTION
    return Regime(label, trend, momentum, votes)


# ---------------------------------------------------------------------------
# Flags
# ---------------------------------------------------------------------------

FLAG_RULES = f"""\
Rotating in: 4w RS > 0, 4w RS higher than it was one week earlier, and
12w RS <= +{universe.FLAT_BAND:.0%} (flat or down).
Rolling over: 4w RS < 0, 4w RS lower than it was one week earlier, and
12w RS >= -{universe.FLAT_BAND:.0%} (flat or up).
Candidates are ranked by |4w RS - 12w RS|; at most {universe.MAX_FLAGS} are shown.
Zero flags is a valid result."""


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:+.1f}%"


def flag_sectors(table: pd.DataFrame) -> pd.DataFrame:
    """Add ``flag`` and ``flag_reason``; at most MAX_FLAGS rows are flagged."""
    out = table.copy()
    out["flag"] = ""
    out["flag_reason"] = ""
    candidates = []
    for idx, row in out.iterrows():
        rs4, prev, rs12 = (_finite(row.get(k)) for k in ("rs_4w", "rs_4w_prev_week", "rs_12w"))
        if rs4 is None or prev is None or rs12 is None:
            continue
        if rs4 > 0 and rs4 > prev and rs12 <= universe.FLAT_BAND:
            kind = universe.ROTATING_IN
        elif rs4 < 0 and rs4 < prev and rs12 >= -universe.FLAT_BAND:
            kind = universe.ROLLING_OVER
        else:
            continue
        reason = (
            f"4w RS {_pct(rs4)} (was {_pct(prev)} a week earlier) vs 12w RS {_pct(rs12)}"
        )
        candidates.append((abs(rs4 - rs12), row["ticker"], idx, kind, reason))
    candidates.sort(key=lambda c: (-c[0], c[1]))
    for _, _, idx, kind, reason in candidates[: universe.MAX_FLAGS]:
        out.at[idx, "flag"] = kind
        out.at[idx, "flag_reason"] = reason
    return out


# ---------------------------------------------------------------------------
# Whole screen
# ---------------------------------------------------------------------------


@dataclass
class ScreenResult:
    asof: pd.Timestamp
    last_session: pd.Timestamp | None
    sectors: pd.DataFrame
    def_cyc: RatioMetrics
    breadth: RatioMetrics
    copper_gold: RatioMetrics
    macro: list[MacroMetrics]
    regime: Regime
    price_sources: dict[str, str]
    notes: list[str]


def run_screen(
    prices: pd.DataFrame,
    fred: dict[str, tuple[pd.Series, str]],
    asof: pd.Timestamp,
    price_sources: dict[str, str] | None = None,
) -> ScreenResult:
    """Everything the report needs. Inputs after ``asof`` are dropped first."""
    asof = pd.Timestamp(asof).normalize()
    prices = prices.loc[prices.index <= asof] if prices is not None and not prices.empty else pd.DataFrame()
    t = last_session(prices, asof)
    sectors = flag_sectors(sector_table(prices, t))
    def_cyc = ratio_metrics(
        "Defensives / cyclicals",
        "geo-mean(XLP, XLU, XLV) / geo-mean(XLY, XLI, XLF)",
        basket_ratio_series(prices, universe.DEFENSIVES, universe.CYCLICALS),
        t,
    )
    breadth = ratio_metrics(
        "Equal-weight / cap-weight",
        "RSP / SPY",
        basket_ratio_series(prices, [universe.EQUAL_WEIGHT], [universe.BENCHMARK]),
        t,
    )
    copper_gold = ratio_metrics(
        "Copper / gold",
        "CPER / GLD",
        basket_ratio_series(prices, [universe.COPPER], [universe.GOLD]),
        t,
    )
    macro = []
    for spec in universe.FRED_SERIES:
        levels, source = fred.get(spec.series_id, (pd.Series(dtype="float64"), "missing"))
        levels = levels.loc[levels.index <= asof] if not levels.empty else levels
        macro.append(macro_metrics(spec, levels, asof, source))
    hy = next((m for m in macro if m.series_id == universe.HY_OAS_SERIES), None)
    regime = classify_regime(def_cyc, copper_gold, hy if hy and hy.status == "ok" else None, breadth)
    notes = []
    if t is None:
        notes.append("SPY has no session within a week of the as-of date; price metrics are missing.")
    return ScreenResult(
        asof=asof,
        last_session=t,
        sectors=sectors,
        def_cyc=def_cyc,
        breadth=breadth,
        copper_gold=copper_gold,
        macro=macro,
        regime=regime,
        price_sources=dict(price_sources or {}),
        notes=notes,
    )
