"""
Shared walk-forward / research-card performance metrics.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

import config


def periods_per_year_from_step(rebalance_step_months: int) -> float:
    return 12.0 / float(rebalance_step_months)


def exclude_error_windows(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop rebalance windows recorded with Status='error'.

    A failed fit is not a 0% return. Sharpe, drawdown, hit rate, and turnover
    must be computed on this view. Frames with no Status column are unchanged.
    """
    if frame is None or len(frame) == 0 or "Status" not in getattr(frame, "columns", []):
        return frame
    status = frame["Status"].astype(str).str.strip().str.lower()
    return frame.loc[status != "error"].copy()


def calculate_sharpe_ratio(
    returns_series: pd.Series,
    risk_free_rate: float = 0.03,
    periods_per_year: float = 4.0,
) -> float:
    """Annualized Sharpe for fixed-horizon period returns."""
    if returns_series is None or len(returns_series) == 0 or float(returns_series.std()) == 0:
        return 0.0
    mean_period_ret = float(returns_series.mean())
    std_period_ret = float(returns_series.std())
    rf_period = (1 + risk_free_rate) ** (1 / periods_per_year) - 1
    return ((mean_period_ret - rf_period) * periods_per_year) / (
        std_period_ret * np.sqrt(periods_per_year)
    )


def flat_period_risk_free(risk_free_rate: float, periods_per_year: float) -> float:
    """Convert an annual risk-free rate into one holding-period return."""
    return (1.0 + float(risk_free_rate)) ** (1.0 / float(periods_per_year)) - 1.0


def _monthly_rf_series(rf_monthly: pd.Series) -> pd.Series:
    values = pd.to_numeric(rf_monthly, errors="coerce")
    if isinstance(values.index, pd.PeriodIndex):
        idx = values.index
    else:
        idx = pd.to_datetime(values.index).to_period("M")
    out = pd.Series(values.to_numpy(), index=idx, dtype=float)
    return out.groupby(level=0).last().dropna()


def average_ken_french_period_rf(
    rf_monthly: Optional[pd.Series],
    holding_start,
    holding_end,
    *,
    fallback_annual: float,
    periods_per_year: float,
) -> tuple[float, str]:
    """Holding-period risk-free return from the average Ken French monthly RF.

    Months inside ``[holding_start, holding_end]`` are averaged, then that
    average monthly rate is compounded across the calendar length of the
    window. A window with no RF print returns the flat annual fallback on
    the same horizon, and the source label ``"flat_fallback"``.
    """
    fallback = flat_period_risk_free(fallback_annual, periods_per_year)
    if rf_monthly is None or len(rf_monthly) == 0:
        return fallback, "flat_fallback"
    rf = _monthly_rf_series(rf_monthly)
    if rf.empty:
        return fallback, "flat_fallback"
    try:
        start = pd.Period(pd.Timestamp(holding_start), freq="M")
        end = pd.Period(pd.Timestamp(holding_end), freq="M")
    except (TypeError, ValueError):
        return fallback, "flat_fallback"
    if pd.isna(start) or pd.isna(end) or end < start:
        return fallback, "flat_fallback"
    window = rf.loc[(rf.index >= start) & (rf.index <= end)]
    if window.empty:
        return fallback, "flat_fallback"
    avg = float(window.mean())
    if not np.isfinite(avg):
        return fallback, "flat_fallback"
    span = end - start
    n_steps = int(span.n) if hasattr(span, "n") else int(span)
    n_months = n_steps + 1
    return float((1.0 + avg) ** n_months - 1.0), "ken_french"


def holding_window_rf_series(
    holding_start: pd.Series,
    holding_end: pd.Series,
    rf_monthly: Optional[pd.Series],
    *,
    fallback_annual: float,
    periods_per_year: float,
) -> tuple[pd.Series, str]:
    """One compounded Ken French RF per holding window, plus a source label.

    The label is ``ken_french`` when every window had an RF print,
    ``flat_fallback`` when none did, and ``mixed`` otherwise.
    """
    values: list[float] = []
    sources: list[str] = []
    for start, end in zip(holding_start, holding_end):
        rf, source = average_ken_french_period_rf(
            rf_monthly,
            start,
            end,
            fallback_annual=fallback_annual,
            periods_per_year=periods_per_year,
        )
        values.append(rf)
        sources.append(source)
    if sources and all(source == "ken_french" for source in sources):
        label = "ken_french"
    elif any(source == "ken_french" for source in sources):
        label = "mixed"
    else:
        label = "flat_fallback"
    return pd.Series(values, index=getattr(holding_start, "index", None), dtype=float), label


def calculate_sharpe_ratio_from_period_rf(
    returns_series: pd.Series,
    period_rf: pd.Series | float,
    periods_per_year: float = 4.0,
) -> float:
    """Annualized Sharpe using a risk-free return matched to each period.

    ``period_rf`` is the holding-period risk-free return (the average Ken
    French monthly RF in that window, compounded). Excess return is
    ``r_t - rf_t``. A constant ``period_rf`` matches ``calculate_sharpe_ratio``
    for the annual rate that converts to that same period return. NaN
    strategy returns are dropped. Empty input or zero excess volatility
    returns 0.0.
    """
    if returns_series is None or len(returns_series) == 0:
        return 0.0
    rets = pd.to_numeric(returns_series, errors="coerce").astype(float)
    if isinstance(period_rf, pd.Series):
        rf = pd.to_numeric(period_rf, errors="coerce").astype(float)
        if len(rf) == len(rets):
            rf = pd.Series(rf.to_numpy(), index=rets.index)
        else:
            rf = rf.reindex(rets.index)
    else:
        rf = pd.Series(float(period_rf), index=rets.index, dtype=float)
    aligned = pd.concat([rets.rename("r"), rf.rename("rf")], axis=1).dropna()
    if aligned.empty:
        return 0.0
    excess = aligned["r"] - aligned["rf"]
    std = float(excess.std())
    if not np.isfinite(std) or std == 0.0:
        return 0.0
    return float(excess.mean() / std * np.sqrt(float(periods_per_year)))


def annualized_volatility(returns_series: pd.Series, periods_per_year: float = 4.0) -> float:
    if returns_series is None or len(returns_series) == 0:
        return 0.0
    return float(returns_series.std() * np.sqrt(periods_per_year))


def load_ken_french_rf_monthly() -> Optional[pd.Series]:
    """Load Ken French monthly RF from the local factors cache (decimal rate)."""
    path = Path(getattr(config, "DATA_DIR", "data")) / "fama_french_factors.csv"
    if not path.is_file():
        alt = Path("data") / "fama_french_factors.csv"
        path = alt if alt.is_file() else path
    if not path.is_file():
        return None
    raw = pd.read_csv(path)
    if "RF" not in raw.columns or "Date" not in raw.columns:
        return None
    idx = pd.to_datetime(raw["Date"], format="%Y-%m").dt.to_period("M")
    values = pd.to_numeric(raw["RF"], errors="coerce")
    return pd.Series(values.to_numpy(), index=idx, dtype=float).dropna()


def ken_french_daily_rf_series(
    rf_monthly: pd.Series,
    trading_days: pd.DatetimeIndex,
    *,
    fallback_annual: float,
) -> tuple[pd.Series, str]:
    """
    Forward-fill monthly Ken French RF to each trading day.

    Within a calendar month, the monthly rate is split evenly in log space:
    ``daily_rf = (1 + rf_month) ** (1 / n_trading_days_in_month) - 1``.
    """
    flat_daily = (1.0 + float(fallback_annual)) ** (1.0 / 252.0) - 1.0
    monthly = _monthly_rf_series(rf_monthly)
    if monthly.empty or trading_days is None or len(trading_days) == 0:
        return (
            pd.Series(flat_daily, index=trading_days, dtype=float),
            "flat_fallback",
        )
    days = pd.DatetimeIndex(pd.to_datetime(trading_days)).normalize()
    month_counts = days.to_series().groupby(days.to_period("M")).size()
    out: list[float] = []
    sources: list[str] = []
    for dt in days:
        per = dt.to_period("M")
        n = int(month_counts.get(per, 0))
        if per in monthly.index and n > 0:
            rm = float(monthly.loc[per])
            out.append((1.0 + rm) ** (1.0 / n) - 1.0)
            sources.append("ken_french")
        else:
            out.append(flat_daily)
            sources.append("flat_fallback")
    label = (
        "ken_french"
        if sources and all(s == "ken_french" for s in sources)
        else (
            "mixed"
            if any(s == "ken_french" for s in sources)
            else "flat_fallback"
        )
    )
    return pd.Series(out, index=days, dtype=float), label


def daily_returns_from_wealth(wealth: pd.Series) -> pd.Series:
    """Simple returns from a level wealth series."""
    if wealth is None or len(wealth) < 2:
        return pd.Series(dtype=float)
    return wealth.pct_change().dropna().astype(float)


def max_drawdown_from_wealth(wealth: pd.Series) -> float:
    """Peak-to-trough drawdown on a wealth level path (negative or zero)."""
    if wealth is None or len(wealth) == 0:
        return 0.0
    path = pd.to_numeric(wealth, errors="coerce").astype(float).dropna()
    if path.empty:
        return 0.0
    peak = path.cummax()
    dd = path / peak - 1.0
    return float(dd.min())


def wealth_path(period_returns: Iterable[float], initial_capital: float = 1.0) -> pd.Series:
    value = float(initial_capital)
    out = []
    for r in period_returns:
        value *= 1.0 + float(r)
        out.append(value)
    return pd.Series(out, dtype=float)


def max_drawdown_from_returns(
    period_returns: Iterable[float],
    initial_capital: float = 1.0,
) -> float:
    """Peak-to-trough drawdown on compounded wealth (negative or zero)."""
    path = wealth_path(period_returns, initial_capital=initial_capital)
    if path.empty:
        return 0.0
    peak = path.cummax()
    dd = path / peak - 1.0
    return float(dd.min())


def hit_rate(strategy_returns: pd.Series, benchmark_returns: pd.Series) -> float:
    """Fraction of periods where strategy beats benchmark."""
    s = pd.to_numeric(strategy_returns, errors="coerce")
    b = pd.to_numeric(benchmark_returns, errors="coerce")
    both = pd.concat([s, b], axis=1).dropna()
    if both.empty:
        return float("nan")
    return float((both.iloc[:, 0] > both.iloc[:, 1]).mean())


def total_return_from_path(period_returns: Iterable[float]) -> float:
    value = 1.0
    for r in period_returns:
        value *= 1.0 + float(r)
    return value - 1.0


def summarize_period_returns(
    period_returns: pd.Series,
    *,
    initial_capital: float,
    risk_free_rate: float,
    periods_per_year: float,
    benchmark_returns: Optional[pd.Series] = None,
) -> dict:
    """Roll up a single return series into research-card metrics.

    NaN returns are dropped. They mark a failed or missing window, not a 0%
    return. Filling them with 0 understates volatility and flatters Sharpe.
    """
    original = pd.to_numeric(period_returns, errors="coerce").astype(float)
    rets = original.dropna()
    tot = total_return_from_path(rets)
    final_value = float(initial_capital) * (1.0 + tot)
    out = {
        "n_periods": int(len(rets)),
        "final_value": final_value,
        "total_return": tot,
        "ann_vol": annualized_volatility(rets, periods_per_year),
        "sharpe": calculate_sharpe_ratio(rets, risk_free_rate, periods_per_year),
        "max_drawdown": max_drawdown_from_returns(rets, initial_capital=1.0),
        "hit_rate_vs_benchmark": float("nan"),
        "excess_total_vs_benchmark": float("nan"),
    }
    if benchmark_returns is not None:
        b_raw = pd.to_numeric(benchmark_returns, errors="coerce")
        # Align by position when indexes differ but lengths match the raw series,
        # then drop the same windows the strategy return dropped.
        if len(b_raw) == len(original):
            b_raw = pd.Series(b_raw.to_numpy(), index=original.index)
        else:
            b_raw = b_raw.reindex(original.index)
        b = b_raw.reindex(rets.index).fillna(0.0).astype(float)
        out["hit_rate_vs_benchmark"] = hit_rate(rets, b)
        out["excess_total_vs_benchmark"] = tot - total_return_from_path(b)
    return out


def blend_period_returns(
    left: pd.Series,
    right: pd.Series,
    *,
    left_weight: float,
    right_weight: float,
) -> pd.Series:
    """Weighted sum of aligned period returns (renormalize if a side is missing)."""
    l = pd.to_numeric(left, errors="coerce")
    r = pd.to_numeric(right, errors="coerce")
    idx = l.index.union(r.index)
    l = l.reindex(idx)
    r = r.reindex(idx)
    out = []
    for i in idx:
        lv = l.loc[i]
        rv = r.loc[i]
        lw, rw = float(left_weight), float(right_weight)
        if pd.isna(lv) and pd.isna(rv):
            out.append(0.0)
            continue
        if pd.isna(lv):
            lw, lv = 0.0, 0.0
            rw = 1.0
        if pd.isna(rv):
            rw, rv = 0.0, 0.0
            if lw > 0:
                lw = 1.0
        wsum = lw + rw
        if wsum <= 0:
            out.append(0.0)
        else:
            out.append((lw * float(lv) + rw * float(rv)) / wsum)
    return pd.Series(out, index=idx, dtype=float)
