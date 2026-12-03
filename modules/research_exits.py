"""
Research walk-forward exit rules (not locked_knobs).

Hero (conservative): signal_with_confirmation — score blend of forecast weakness,
trailing underperformance vs VOO, and ETF-leg drawdown. Forecast alone never exits.

Aggressive ablation: signal_forecast_only — N consecutive expected 3M returns ≤ threshold.

Legacy ablation: calendar_3m — fixed rebalance_step_months hold.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np

import config

EXIT_RULES = ("calendar_3m", "signal_with_confirmation", "signal_forecast_only")

# Soft maps for [0, 1] component scores (documented priors; not HOLD_OUT-fit).
FORECAST_WEAK_SOFT_FLOOR = -0.05  # expected 3M ≤ this → score 1
FORECAST_WEAK_SOFT_CEIL = 0.02  # expected 3M ≥ this → score 0
TRAIL_EXCESS_SOFT_FLOOR = -0.08  # 3M excess vs VOO ≤ this → score 1
TRAIL_EXCESS_SOFT_CEIL = 0.0
DRAWDOWN_THRESHOLD = -0.08  # −8% from recent peak → score 1

# Cutoff locked as COVID/BEAR_22 stress prior: forecast alone (max 0.40) cannot fire;
# needs at least one orthogonal leg. Not calibrated on HOLD_OUT.
DEFAULT_CONFIRMATION_CUTOFF = 0.55

DEFAULT_BLEND_WEIGHTS = {
    "forecast_weakness": 0.40,
    "trailing_vs_voo": 0.35,
    "drawdown_gate": 0.25,
}


def resolve_exit_rule(rule: Optional[str] = None) -> str:
    raw = (rule or getattr(config, "RESEARCH_EXIT_RULE", "signal_with_confirmation")).strip()
    key = raw.lower().replace("-", "_")
    if key not in EXIT_RULES:
        raise ValueError(f"Unknown exit_rule={raw!r}; expected one of {EXIT_RULES}")
    return key


def exit_confirmation_assumptions(
    *,
    exit_rule: Optional[str] = None,
) -> dict[str, Any]:
    """Pack / research_card assumptions.exit_confirmation block."""
    rule = resolve_exit_rule(exit_rule)
    weights = dict(getattr(config, "RESEARCH_EXIT_CONFIRMATION_WEIGHTS", DEFAULT_BLEND_WEIGHTS))
    return {
        "exit_rule": rule,
        "weights": {
            "forecast_weakness": float(weights.get("forecast_weakness", 0.40)),
            "trailing_vs_voo": float(weights.get("trailing_vs_voo", 0.35)),
            "drawdown_gate": float(weights.get("drawdown_gate", 0.25)),
        },
        "confirmation_cutoff": float(
            getattr(config, "RESEARCH_EXIT_CONFIRMATION_CUTOFF", DEFAULT_CONFIRMATION_CUTOFF)
        ),
        "drawdown_threshold": float(
            getattr(config, "RESEARCH_EXIT_DRAWDOWN_THRESHOLD", DRAWDOWN_THRESHOLD)
        ),
        "trailing_months": int(getattr(config, "RESEARCH_EXIT_TRAILING_MONTHS", 3)),
        "forecast_only_n": int(
            getattr(config, "RESEARCH_EXIT_FORECAST_ONLY_N", 3)
        ),
        "forecast_only_threshold": float(
            getattr(config, "RESEARCH_EXIT_FORECAST_ONLY_THRESHOLD", -0.01)
        ),
        "forecast_only_n_sensitivity": [2],
        "forecast_only_threshold_sensitivity": [-0.005],
        "max_hold_months": int(getattr(config, "RESEARCH_EXIT_MAX_HOLD_MONTHS", 12)),
        "calendar_step_months": int(
            getattr(config, "RESEARCH_EXIT_CALENDAR_STEP_MONTHS", 3)
        ),
        "cutoff_calibration": "covid_bear22_prior_not_hold_out",
        "note": (
            "Hero uses orthogonal confirmation (forecast never sufficient alone). "
            "Aggressive ablation uses forecast-only N consecutive expected 3M ≤ −1% "
            "(default N=3). calendar_3m is legacy ablation."
        ),
    }


def _unit_interval_score(value: float, soft_floor: float, soft_ceil: float) -> float:
    """Map value onto [0, 1]: soft_floor → 1, soft_ceil → 0 (lower value = weaker)."""
    v = float(value)
    lo = float(soft_floor)
    hi = float(soft_ceil)
    if hi <= lo:
        return 1.0 if v <= lo else 0.0
    if v <= lo:
        return 1.0
    if v >= hi:
        return 0.0
    return float((hi - v) / (hi - lo))


def forecast_weakness_score(
    expected_3m: float,
    *,
    soft_floor: float = FORECAST_WEAK_SOFT_FLOOR,
    soft_ceil: float = FORECAST_WEAK_SOFT_CEIL,
) -> float:
    """0–1 score; higher = weaker expected 3M portfolio return."""
    if expected_3m != expected_3m:  # NaN
        return 0.0
    return _unit_interval_score(expected_3m, soft_floor, soft_ceil)


def trailing_underperformance_score(
    excess_3m_vs_voo: float,
    *,
    soft_floor: float = TRAIL_EXCESS_SOFT_FLOOR,
    soft_ceil: float = TRAIL_EXCESS_SOFT_CEIL,
) -> float:
    """0–1 score; higher = more trailing vs VOO over the rolling window."""
    if excess_3m_vs_voo != excess_3m_vs_voo:
        return 0.0
    return _unit_interval_score(excess_3m_vs_voo, soft_floor, soft_ceil)


def drawdown_gate_score(
    drawdown_from_peak: float,
    *,
    threshold: float = DRAWDOWN_THRESHOLD,
) -> float:
    """
    0–1 score from peak-to-trough drawdown (negative or zero).

    At 0 → 0; at ``threshold`` (e.g. −8%) → 1; beyond threshold stays 1.
    """
    dd = float(drawdown_from_peak)
    if dd != dd:
        return 0.0
    thr = float(threshold)
    if thr >= 0:
        thr = -abs(thr)
    if dd >= 0:
        return 0.0
    if dd <= thr:
        return 1.0
    return float(dd / thr)


def blend_confirmation_score(
    forecast_score: float,
    trailing_score: float,
    drawdown_score: float,
    *,
    weights: Optional[Mapping[str, float]] = None,
) -> float:
    w = dict(weights or DEFAULT_BLEND_WEIGHTS)
    wf = float(w.get("forecast_weakness", 0.40))
    wt = float(w.get("trailing_vs_voo", 0.35))
    wd = float(w.get("drawdown_gate", 0.25))
    total = wf + wt + wd
    if total <= 0:
        return 0.0
    return float(
        (wf * float(forecast_score) + wt * float(trailing_score) + wd * float(drawdown_score))
        / total
    )


def should_exit_confirmation(
    blend: float,
    *,
    cutoff: Optional[float] = None,
) -> bool:
    c = float(
        cutoff
        if cutoff is not None
        else getattr(config, "RESEARCH_EXIT_CONFIRMATION_CUTOFF", DEFAULT_CONFIRMATION_CUTOFF)
    )
    return float(blend) >= c


def forecast_only_exit(
    recent_expected_3m: Sequence[float],
    *,
    n: Optional[int] = None,
    threshold: Optional[float] = None,
) -> bool:
    """True when the last N expected 3M returns are all ≤ threshold."""
    n_req = int(n if n is not None else getattr(config, "RESEARCH_EXIT_FORECAST_ONLY_N", 3))
    thr = float(
        threshold
        if threshold is not None
        else getattr(config, "RESEARCH_EXIT_FORECAST_ONLY_THRESHOLD", -0.01)
    )
    if n_req <= 0 or len(recent_expected_3m) < n_req:
        return False
    tail = [float(x) for x in recent_expected_3m[-n_req:]]
    if any(x != x for x in tail):  # NaN
        return False
    return all(x <= thr for x in tail)


def compound_returns(returns: Sequence[float]) -> float:
    if not returns:
        return 0.0
    out = 1.0
    for r in returns:
        out *= 1.0 + float(r)
    return out - 1.0


def trailing_excess_vs_benchmark(
    strategy_monthly: Sequence[float],
    bench_monthly: Sequence[float],
    *,
    window: int = 3,
) -> Optional[float]:
    if len(strategy_monthly) < window or len(bench_monthly) < window:
        return None
    s = compound_returns(strategy_monthly[-window:])
    b = compound_returns(bench_monthly[-window:])
    return float(s - b)


def wealth_drawdown(wealth_path: Sequence[float], *, lookback: Optional[int] = 3) -> float:
    """
    Drawdown vs recent peak on a wealth path (1.0 = start).

    ``lookback`` months ≈ 63 trading days on the research month-end clock.
    """
    if not wealth_path:
        return 0.0
    path = [float(x) for x in wealth_path]
    if lookback is not None and lookback > 0:
        path = path[-lookback:]
    peak = max(path)
    if peak <= 0:
        return 0.0
    return float(path[-1] / peak - 1.0)


def evaluate_month_scores(
    *,
    expected_3m: float,
    strategy_monthly: Sequence[float],
    voo_monthly: Sequence[float],
    wealth_path: Sequence[float],
    weights: Optional[Mapping[str, float]] = None,
    trailing_months: int = 3,
    drawdown_threshold: float = DRAWDOWN_THRESHOLD,
) -> dict[str, float]:
    excess = trailing_excess_vs_benchmark(
        strategy_monthly, voo_monthly, window=trailing_months
    )
    trail = trailing_underperformance_score(excess if excess is not None else 0.0)
    if excess is None:
        trail = 0.0
    dd = wealth_drawdown(wealth_path, lookback=trailing_months)
    f = forecast_weakness_score(expected_3m)
    d = drawdown_gate_score(dd, threshold=drawdown_threshold)
    blend = blend_confirmation_score(f, trail, d, weights=weights)
    return {
        "forecast_weakness": f,
        "trailing_vs_voo": trail,
        "drawdown_gate": d,
        "blend": blend,
        "drawdown": dd,
        "trailing_excess_vs_voo": float(excess) if excess is not None else float("nan"),
        "expected_3m": float(expected_3m),
    }


def decide_exit(
    exit_rule: str,
    *,
    scores: Mapping[str, float],
    recent_expected_3m: Sequence[float],
    months_held: int,
    max_hold_months: int,
    cutoff: Optional[float] = None,
    forecast_only_n: Optional[int] = None,
    forecast_only_threshold: Optional[float] = None,
) -> tuple[bool, str]:
    """
    Return (should_exit, reason).

    Reasons: confirmation | forecast_only | max_hold | none
    """
    rule = resolve_exit_rule(exit_rule)
    if months_held >= max_hold_months:
        return True, "max_hold"
    if rule == "calendar_3m":
        return False, "none"
    if rule == "signal_with_confirmation":
        if should_exit_confirmation(float(scores.get("blend", 0.0)), cutoff=cutoff):
            return True, "confirmation"
        return False, "none"
    if rule == "signal_forecast_only":
        if forecast_only_exit(
            recent_expected_3m, n=forecast_only_n, threshold=forecast_only_threshold
        ):
            return True, "forecast_only"
        return False, "none"
    return False, "none"


def pearson_corr(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    if len(a) < 2 or len(a) != len(b):
        return None
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return None
    c = np.corrcoef(x, y)[0, 1]
    if c != c:
        return None
    return float(c)


def summarize_exit_diagnostics(
    rows: Iterable[Mapping[str, Any]],
    *,
    hit_rate_vs_peer: Optional[float] = None,
) -> dict[str, Any]:
    """
    Aggregate exit count, holding-period distribution, and hero vs forecast-only correlation.

    Expects per-window keys: Holding_Months, Exit_Reason, Hero_Exit_Flag,
    Forecast_Only_Exit_Flag (0/1).
    """
    material = list(rows)
    holds = [int(r.get("Holding_Months", 0) or 0) for r in material if r.get("Holding_Months")]
    reasons: dict[str, int] = {}
    for r in material:
        reason = str(r.get("Exit_Reason") or "unknown")
        reasons[reason] = reasons.get(reason, 0) + 1
    hero_flags = [float(r.get("Hero_Exit_Flag", 0) or 0) for r in material]
    fo_flags = [float(r.get("Forecast_Only_Exit_Flag", 0) or 0) for r in material]
    dist: dict[str, int] = {}
    for h in holds:
        key = str(h)
        dist[key] = dist.get(key, 0) + 1
    n_signal_exits = sum(
        1
        for r in material
        if str(r.get("Exit_Reason")) in {"confirmation", "forecast_only"}
    )
    return {
        "n_windows": len(material),
        "n_signal_exits": n_signal_exits,
        "exit_reasons": reasons,
        "holding_months": {
            "min": int(min(holds)) if holds else None,
            "max": int(max(holds)) if holds else None,
            "mean": float(sum(holds) / len(holds)) if holds else None,
            "median": float(sorted(holds)[len(holds) // 2]) if holds else None,
            "distribution": dist,
        },
        "hit_rate_vs_peer": hit_rate_vs_peer,
        "n_hero_exits": int(sum(hero_flags)),
        "n_forecast_only_exits": int(sum(fo_flags)),
        "hero_vs_forecast_only_exit_corr": pearson_corr(hero_flags, fo_flags),
        "note": (
            "Hero confirmation should exit less often than forecast-only in chop; "
            "correlation compares per-window exit flags."
        ),
    }


def periods_per_year_from_holds(holding_months: Sequence[int], *, fallback_step: int = 3) -> float:
    """Annualization factor from realized holding lengths."""
    holds = [int(h) for h in holding_months if int(h) > 0]
    if not holds:
        return 12.0 / float(max(fallback_step, 1))
    mean_h = sum(holds) / len(holds)
    if mean_h <= 0:
        return 12.0 / float(max(fallback_step, 1))
    return 12.0 / float(mean_h)
