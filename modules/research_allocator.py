"""
Research-card book mix: VIX → ETF/options guideline schedule (hero default).

Peak 50% options at VIX 26; −10 pp per 2-VIX knot toward 10% at VIX ≤18 and ≥32.
Lagged / start-of-window VIX only.

At each rebalance / exit window:
  - Options realized tracks the VIX target (step-up and step-down).
  - Options increases are funded from the ETF sleeve (no mid-window sells).
  - Options decreases free capacity back into ETFs.
  - ETF realized = 1 − options realized; cash / RF ≈ 0% (no idle stub).

`RESEARCH_ETF_WEIGHT` sizes the ETF walk-forward capital sleeve only — it is not
a binding book-mix floor.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import pandas as pd

import config

# Canonical knots (VIX → options weight fraction of total book).
VIX_OPTIONS_KNOTS: tuple[tuple[float, float], ...] = (
    (18.0, 0.10),
    (20.0, 0.20),
    (22.0, 0.30),
    (24.0, 0.40),
    (26.0, 0.50),
    (28.0, 0.40),
    (30.0, 0.30),
    (32.0, 0.10),
)

# Treat cash ≤ this as fully invested (float dust only; no explicit buffer).
_FULLY_INVESTED_CASH_EPS = 1e-9


def options_weight_target_from_vix(vix: float) -> float:
    """Piecewise-linear map from VIX to target options share (0–1)."""
    v = float(vix)
    lo_knot, lo_w = VIX_OPTIONS_KNOTS[0]
    hi_knot, hi_w = VIX_OPTIONS_KNOTS[-1]
    if v <= lo_knot:
        return lo_w
    if v >= hi_knot:
        return hi_w
    for (x0, w0), (x1, w1) in zip(VIX_OPTIONS_KNOTS[:-1], VIX_OPTIONS_KNOTS[1:]):
        if x0 <= v <= x1:
            if x1 == x0:
                return w1
            t = (v - x0) / (x1 - x0)
            return w0 + t * (w1 - w0)
    return hi_w


def advance_options_weight_realized(
    target: float,
    prev_realized: Optional[float],
    *,
    no_force_sell: bool = True,
) -> float:
    """
    Update realized options weight at a rebalance / exit window.

    - First window: realized = target.
    - Target rises: realized steps up to target, funded from the ETF sleeve
      (no mid-window ETF liquidation — this helper only runs at window edges).
    - Target falls: realized steps down to target; freed capacity → ETFs.

    ``no_force_sell`` is retained for call-site compatibility. Under the ETF-
    residual policy it does not sticky-hold an overweight options book: both
    step-up and step-down follow the target at the window boundary.
    """
    t = float(max(0.0, min(1.0, target)))
    if prev_realized is None:
        return t
    # Window-edge policy: always match target. Mid-window path is out of scope.
    _ = no_force_sell, prev_realized
    return t


def mix_weights_for_window(
    target_options: float,
    realized_options: float,
) -> dict[str, float]:
    """
    Target / realized ETF and cash weights (sum to 1).

    ETF realized absorbs all unused capacity: ``1 - options_realized``.
    Cash / RF is ≈ 0% — no explicit cash buffer is required today; residual
    cash is float dust only (documented for honesty if ever non-zero).
    """
    o_t = float(max(0.0, min(1.0, target_options)))
    o_r = float(max(0.0, min(1.0, realized_options)))
    e_t = 1.0 - o_t
    e_r = 1.0 - o_r
    cash_r = max(0.0, 1.0 - e_r - o_r)
    return {
        "options_weight_target": o_t,
        "etf_weight_target": e_t,
        "options_weight_realized": o_r,
        "etf_weight_realized": e_r,
        "cash_weight_realized": cash_r,
    }


def holding_start_to_month_ts(holding_start: str) -> pd.Timestamp:
    if len(holding_start) == 7:
        return pd.Timestamp(holding_start + "-01")
    return pd.Timestamp(holding_start)


def lagged_vix_for_holding_start(
    holding_start: str,
    vix_monthly: pd.Series,
    *,
    lag_months: int = 1,
) -> tuple[Optional[float], Optional[str]]:
    """
    VIX as-of strictly before the holding window (monthly series).

    Returns (vix level, as-of period string).
    """
    if vix_monthly is None or vix_monthly.empty:
        return None, None
    start = holding_start_to_month_ts(holding_start)
    series = pd.to_numeric(vix_monthly, errors="coerce").dropna().sort_index()
    if series.empty:
        return None, None
    prior = start.to_period("M") - lag_months
    if prior in series.index:
        val = float(series.loc[prior])
        return val, str(prior)
    # Fallback: latest month strictly before the holding window.
    idx = series.index
    comparable = []
    for ix in idx:
        try:
            p = ix if isinstance(ix, pd.Period) else pd.Period(pd.Timestamp(ix), freq="M")
        except Exception:  # noqa: BLE001
            continue
        if p < start.to_period("M"):
            comparable.append((p, ix))
    if not comparable:
        return None, None
    p_last, ix_last = sorted(comparable, key=lambda t: t[0])[-1]
    return float(series.loc[ix_last]), str(p_last)


def load_research_vix_monthly(
    path: Optional[Path] = None,
) -> pd.Series:
    """Load monthly VIX from repo macro cache (no network)."""
    macro_path = Path(path) if path else Path("data/macro_indicators.csv")
    if not macro_path.is_file():
        return pd.Series(dtype=float)
    df = pd.read_csv(macro_path)
    date_col = "DATE" if "DATE" in df.columns else df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()
    if "vix" not in df.columns:
        return pd.Series(dtype=float)
    if len(df) > 500:
        df = df.resample("ME").last()
    df.index = df.index.to_period("M")
    return pd.to_numeric(df["vix"], errors="coerce").dropna()


def build_window_mix_series(
    holding_starts: list[str],
    vix_monthly: pd.Series,
    *,
    prev_realized_options: Optional[float] = None,
) -> tuple[list[dict[str, Any]], Optional[float]]:
    """Per rebalance window: VIX, targets, realized mix (carries state)."""
    rows: list[dict[str, Any]] = []
    realized = prev_realized_options
    for hs in holding_starts:
        vix, vix_asof = lagged_vix_for_holding_start(hs, vix_monthly)
        if vix is None:
            o_target = float(config.RESEARCH_OPTIONS_WEIGHT)
            weights = mix_weights_for_window(o_target, o_target)
            rows.append(
                {
                    "holding_start": hs,
                    "vix_lagged": None,
                    "vix_asof": None,
                    **weights,
                }
            )
            realized = o_target
            continue
        o_target = options_weight_target_from_vix(vix)
        realized = advance_options_weight_realized(o_target, realized)
        weights = mix_weights_for_window(o_target, realized)
        rows.append(
            {
                "holding_start": hs,
                "vix_lagged": vix,
                "vix_asof": vix_asof,
                **weights,
            }
        )
    return rows, realized


def blend_period_returns_dynamic(
    etf: pd.Series,
    opt: pd.Series,
    mix_rows: list[dict[str, Any]],
    *,
    rf_per_period: pd.Series | float,
) -> pd.Series:
    """Weighted sleeve returns; RF stub only if cash_weight > 0 (normally ~0)."""
    etf_s = pd.to_numeric(etf, errors="coerce")
    opt_s = pd.to_numeric(opt, errors="coerce")
    idx = etf_s.index
    out = []
    for i, ix in enumerate(idx):
        row = mix_rows[i] if i < len(mix_rows) else mix_rows[-1] if mix_rows else {}
        ew = float(row.get("etf_weight_realized", 1.0 - float(row.get("options_weight_realized", 0.0))))
        ow = float(row.get("options_weight_realized", config.RESEARCH_OPTIONS_WEIGHT))
        cw = float(row.get("cash_weight_realized", 0.0))
        ev = float(etf_s.loc[ix]) if pd.notna(etf_s.loc[ix]) else 0.0
        ov = float(opt_s.loc[ix]) if pd.notna(opt_s.loc[ix]) else 0.0
        if isinstance(rf_per_period, pd.Series):
            rv = float(rf_per_period.iloc[i]) if i < len(rf_per_period) else float(rf_per_period.iloc[-1])
        else:
            rv = float(rf_per_period)
        out.append(ew * ev + ow * ov + cw * rv)
    return pd.Series(out, index=idx, dtype=float)


def mix_summary_stats(mix_rows: list[dict[str, Any]]) -> dict[str, float]:
    """Min / mean / max helpers plus invested-time honesty metrics."""
    if not mix_rows:
        return {}
    keys = (
        "options_weight_target",
        "options_weight_realized",
        "etf_weight_target",
        "etf_weight_realized",
        "cash_weight_realized",
    )

    def _stats(name: str) -> dict[str, float]:
        vals = [float(r[name]) for r in mix_rows if r.get(name) is not None]
        if not vals:
            return {}
        return {
            f"{name}_min": min(vals),
            f"{name}_mean": sum(vals) / len(vals),
            f"{name}_max": max(vals),
        }

    out: dict[str, float] = {}
    for k in keys:
        out.update(_stats(k))

    invested = []
    fully = 0
    for r in mix_rows:
        cash = float(r.get("cash_weight_realized", 0.0) or 0.0)
        etf = float(r.get("etf_weight_realized", 0.0) or 0.0)
        opt = float(r.get("options_weight_realized", 0.0) or 0.0)
        invested.append(etf + opt)
        if cash <= _FULLY_INVESTED_CASH_EPS:
            fully += 1
    if invested:
        out["avg_pct_invested"] = sum(invested) / len(invested)
        out["pct_time_fully_invested"] = fully / len(invested)
    return out


def book_mix_enabled() -> bool:
    mode = str(getattr(config, "RESEARCH_BOOK_MIX_MODE", "fixed_50_50"))
    return mode == "vix_schedule"
