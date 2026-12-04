"""
Point-in-time options sleeve research backtest (Wave D / checklist #10).

Honest / crude by design:
- IVR from stored ATM IV history only (CSV or Supabase) — never invents IV.
- Factor axis uses a documented stand-in: cross-sectional z-score of trailing
  ~3M underlying returns over Phase 1 names (same ±0.5 gates as production).
- No historical option chain: strikes via OTM% proxies; marks via Black–Scholes
  with contemporaneous ATM IV when available.
- Exits: 50% of credit take-profit, 2× credit stop, else expiry intrinsic.
"""

from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Literal, Optional

import numpy as np
import pandas as pd

import config
from modules.black_scholes_iv import black_scholes_price
from modules.iv_rank import iv_rank_from_series
from modules.options_composite import normalize_phase1_composites
from modules.options_backtest_pricing import (
    conservative_debit_to_close,
    estimate_backtest_entry_credit,
    options_round_trip_fees_usd,
)
from modules.options_orders import preferred_width
from modules.options_sleeve import (
    PHASE1_OPTIONABLE_ETFS,
    Structure,
    build_signal,
    etf_sector,
    per_trade_margin_budget_usd,
)


ExitReason = Literal["take_profit", "stop", "expiry", "skip", "no_data"]
RegimeGate = Literal["off", "production", "strict"]


def resolve_regime_gate(regime_gate: Optional[RegimeGate] = None) -> tuple[RegimeGate, bool, float]:
    """
  Return (gate_label, enforce_ivr_entry, ivr_floor).

  off: no IVR floor (ablation). production: OPTIONS_IVR_MIN. strict: research sticker
  OPTIONS_BACKTEST_REQUIRE_IVR_ABOVE (default equals production min).
  """
    raw = regime_gate or getattr(config, "OPTIONS_BACKTEST_REGIME_GATE", "strict")
    gate = str(raw).strip().lower()
    if gate not in {"off", "production", "strict"}:
        raise ValueError(f"Unknown regime_gate {raw!r}; choose off, production, or strict.")
    if gate == "off":
        return "off", False, 0.0
    if gate == "production":
        floor = float(getattr(config, "OPTIONS_IVR_MIN", 30.0))
        return "production", True, floor
    default_min = float(getattr(config, "OPTIONS_IVR_MIN", 30.0))
    floor = float(getattr(config, "OPTIONS_BACKTEST_REQUIRE_IVR_ABOVE", default_min))
    return "strict", True, floor


@dataclass(frozen=True)
class SleeveTradeResult:
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    ticker: str
    structure: Structure
    iv_rank: float
    composite: float
    credit: float
    width: float
    qty: int
    pnl_usd: float
    exit_reason: ExitReason
    max_loss_usd: float
    stale_iv_mark_days: int = 0
    entry_pricing_mode: str = "mid_fallback"
    exit_pricing_mode: str = "mid_fallback"
    fees_usd: float = 0.0
    entry_spot: float = 0.0
    short_delta: float = 0.25


@dataclass(frozen=True)
class SleeveBacktestResult:
    trades: pd.DataFrame
    skips_by_reason: dict[str, int] = field(default_factory=dict)
    skips_by_ticker: dict[str, dict[str, int]] = field(default_factory=dict)


class _SkipLedger:
    def __init__(self) -> None:
        self.by_reason: dict[str, int] = defaultdict(int)
        self.by_ticker: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    def record(self, ticker: str, reason: str, count: int = 1) -> None:
        if count <= 0:
            return
        t = str(ticker).upper()
        self.by_reason[reason] += count
        self.by_ticker[t][reason] += count

    def as_result_maps(
        self,
    ) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
        by_reason = dict(self.by_reason)
        by_ticker = {
            t: dict(reasons) for t, reasons in sorted(self.by_ticker.items())
        }
        return by_reason, by_ticker


def _infer_source_from_path(path: Path) -> Optional[str]:
    name = path.name.lower()
    if "databento" in name:
        return "databento_cbbo"
    if "bootstrap" in name or "refresh" in name:
        return "thetadata_eod"
    return None


def _prepare_iv_frame(
    raw: pd.DataFrame, path: Path, *, file_ord: int
) -> pd.DataFrame:
    required = {"ticker", "as_of_date", "atm_iv"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(
            f"{path}: missing required columns {sorted(missing)} "
            f"(need ticker, as_of_date, atm_iv, and source or inferrable filename)."
        )

    out = raw.copy()
    out["ticker"] = out["ticker"].astype(str).str.upper()
    out["as_of_date"] = pd.to_datetime(out["as_of_date"]).dt.normalize()
    out["atm_iv"] = pd.to_numeric(out["atm_iv"], errors="coerce")

    inferred = _infer_source_from_path(path)
    if "source" in out.columns:
        out["source"] = out["source"].astype(str).str.strip()
        if inferred:
            out.loc[out["source"].isin(["", "nan", "None"]), "source"] = inferred
    elif inferred:
        out["source"] = inferred
    else:
        raise ValueError(
            f"{path}: no source column and filename does not imply databento or thetadata."
        )

    if "iv_pricing" not in out.columns:
        out["iv_pricing"] = "r0q0"
    else:
        out["iv_pricing"] = out["iv_pricing"].fillna("r0q0").astype(str)

    if "spot" in out.columns:
        out["spot"] = pd.to_numeric(out["spot"], errors="coerce")
    if "rate" in out.columns:
        out["rate"] = pd.to_numeric(out["rate"], errors="coerce")
    if "dividend_yield" in out.columns:
        out["dividend_yield"] = pd.to_numeric(out["dividend_yield"], errors="coerce")

    out = out.dropna(subset=["ticker", "as_of_date", "atm_iv"])
    out["_file_ord"] = file_ord
    return out


def _source_priority_rank(source: str, priority: tuple[str, ...]) -> int:
    try:
        return priority.index(str(source))
    except ValueError:
        return len(priority)


def _dedupe_iv_rows(
    combined: pd.DataFrame,
    *,
    source_priority: tuple[str, ...],
) -> pd.DataFrame:
    if combined.empty:
        return combined
    work = combined.copy()
    work["_source_rank"] = work["source"].map(
        lambda s: _source_priority_rank(s, source_priority)
    )
    if "iv_pricing" in work.columns:
        work["_iv_pricing_pref"] = work["iv_pricing"].map(
            lambda v: 0 if str(v).lower() == "dtb3_ttm" else 1
        )
        sort_cols = [
            "ticker",
            "as_of_date",
            "_source_rank",
            "_iv_pricing_pref",
            "_file_ord",
        ]
        asc = [True, True, True, True, False]
    else:
        sort_cols = ["ticker", "as_of_date", "_source_rank", "_file_ord"]
        asc = [True, True, True, False]
    work = work.sort_values(sort_cols, ascending=asc, kind="mergesort")
    out = work.drop_duplicates(["ticker", "as_of_date"], keep="first")
    return out.drop(
        columns=["_file_ord", "_source_rank", "_iv_pricing_pref"], errors="ignore"
    )


def _check_mixed_iv_pricing(history: pd.DataFrame, *, allow_mixed: bool) -> None:
    if allow_mixed or "iv_pricing" not in history.columns:
        return
    for ticker, grp in history.groupby("ticker", sort=True):
        distinct = sorted({str(v) for v in grp["iv_pricing"].dropna().unique()})
        if len(distinct) > 1:
            raise ValueError(
                f"Ticker {ticker} mixes iv_pricing values {distinct}. "
                "Pass --allow-mixed-pricing to run anyway."
            )


def load_iv_history(
    paths: list[Path] | None = None,
    *,
    from_supabase: bool = False,
    source_priority: tuple[str, ...] = ("databento_cbbo", "thetadata_eod"),
    allow_mixed_pricing: bool = False,
) -> pd.DataFrame:
    """
    Load ATM IV history from explicit CSV paths and/or Supabase.

    Raises if no data — callers must not invent rows. When ``from_supabase`` is
    True, only Supabase is read (no local fallback).
    """
    if from_supabase:
        raw = _fetch_iv_from_supabase()
        if raw is None or raw.empty:
            raise FileNotFoundError(
                "Supabase option_iv_history returned no rows. "
                "Refusing to synthesize IV."
            )
        out = _prepare_iv_frame(raw, Path("<supabase>"), file_ord=0)
    else:
        if not paths:
            raise FileNotFoundError(
                "No option_iv_history source. Provide repeatable --iv-csv paths "
                "or pass --from-supabase. Refusing to synthesize IV."
            )
        load_paths = [
            Path(p)
            for p in paths
            if not Path(p).name.endswith(".gaps.csv")
        ]
        if not load_paths:
            raise FileNotFoundError(
                "No IV CSV paths to load (only *.gaps.csv given?). "
                "Provide --iv-csv or --from-supabase."
            )
        frames: list[pd.DataFrame] = []
        for i, p in enumerate(load_paths):
            if not p.is_file():
                raise FileNotFoundError(f"IV CSV not found: {p}")
            frames.append(_prepare_iv_frame(pd.read_csv(p), p, file_ord=i))
        out = pd.concat(frames, ignore_index=True)

    out = _dedupe_iv_rows(out, source_priority=source_priority)
    _check_mixed_iv_pricing(out, allow_mixed=allow_mixed_pricing)
    out = out.sort_values(["ticker", "as_of_date", "source"], kind="mergesort")
    if out.empty:
        raise ValueError("IV history loaded but all rows were invalid after cleaning.")
    return out.reset_index(drop=True)


def log_iv_rows_per_ticker(history: pd.DataFrame) -> None:
    """One line per ticker: row count and date span (for CLI logging)."""
    for ticker in sorted(history["ticker"].unique()):
        sub = history.loc[history["ticker"] == ticker, "as_of_date"]
        n = len(sub)
        if n == 0:
            print(f"IV rows {ticker}: 0")
            continue
        print(
            f"IV rows {ticker}: {n} | {sub.min().date()} → {sub.max().date()}"
        )


def _fetch_iv_from_supabase() -> pd.DataFrame:
    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_KEY")
    if not url or not key:
        raise RuntimeError("SUPABASE_URL / SUPABASE_KEY required for --from-supabase")
    from supabase import create_client

    client = create_client(url, key)
    rows: list[dict] = []
    start = 0
    while True:
        batch = (
            client.table("option_iv_history")
            .select(
                "as_of_date,ticker,atm_iv,spot,dte,source,rate,dividend_yield,iv_pricing"
            )
            .order("ticker")
            .order("as_of_date")
            .order("source")
            .range(start, start + 999)
            .execute()
            .data
        )
        if not batch:
            break
        rows.extend(batch)
        if len(batch) < 1000:
            break
        start += 1000
    return pd.DataFrame(rows)


def point_in_time_ivr(
    history: pd.DataFrame,
    ticker: str,
    as_of: pd.Timestamp,
    *,
    lookback_days: Optional[int] = None,
) -> Optional[float]:
    lookback = int(
        lookback_days
        if lookback_days is not None
        else getattr(config, "OPTIONS_BACKTEST_IV_LOOKBACK_DAYS", 365)
    )
    as_of = pd.Timestamp(as_of).normalize()
    start = as_of - pd.Timedelta(days=lookback)
    mask = (
        (history["ticker"] == ticker.upper())
        & (history["as_of_date"] >= start)
        & (history["as_of_date"] <= as_of)
    )
    window = history.loc[mask, "atm_iv"]
    if window.empty:
        return None
    min_obs = int(getattr(config, "OPTIONS_BACKTEST_IVR_MIN_OBS", 120))
    if len(window) < min_obs:
        return None
    return iv_rank_from_series(window)


def _trading_days_after(earlier: pd.Timestamp, later: pd.Timestamp) -> int:
    """Strict trading sessions after ``earlier`` through ``later`` inclusive."""
    earlier = pd.Timestamp(earlier).normalize()
    later = pd.Timestamp(later).normalize()
    if later <= earlier:
        return 0
    return len(pd.bdate_range(earlier + pd.Timedelta(days=1), later))


def _mark_rate_and_div(row: pd.Series) -> tuple[float, float]:
    pricing = str(row.get("iv_pricing", "r0q0") or "r0q0").lower()
    if pricing == "dtb3_ttm":
        rate = row.get("rate", 0.0)
        q = row.get("dividend_yield", 0.0)
        r = float(rate) if pd.notna(rate) else 0.0
        d = float(q) if pd.notna(q) else 0.0
        return r, d
    return 0.0, 0.0


@dataclass(frozen=True)
class IvLookup:
    row: Optional[pd.Series]
    miss_reason: Optional[Literal["missing", "stale"]] = None


def resolve_iv_on_or_before(
    history: pd.DataFrame,
    ticker: str,
    as_of: pd.Timestamp,
    *,
    max_stale_days: Optional[int] = None,
) -> IvLookup:
    as_of = pd.Timestamp(as_of).normalize()
    stale_limit = int(
        max_stale_days
        if max_stale_days is not None
        else getattr(config, "OPTIONS_BACKTEST_MAX_IV_STALE_DAYS", 5)
    )
    sub = history.loc[
        (history["ticker"] == ticker.upper()) & (history["as_of_date"] <= as_of)
    ]
    if sub.empty:
        return IvLookup(row=None, miss_reason="missing")
    row = sub.iloc[-1]
    gap = _trading_days_after(pd.Timestamp(row["as_of_date"]), as_of)
    if gap > stale_limit:
        return IvLookup(row=None, miss_reason="stale")
    return IvLookup(row=row, miss_reason=None)


def atm_iv_on_or_before(
    history: pd.DataFrame,
    ticker: str,
    as_of: pd.Timestamp,
    *,
    max_stale_days: Optional[int] = None,
) -> Optional[float]:
    hit = resolve_iv_on_or_before(
        history, ticker, as_of, max_stale_days=max_stale_days
    )
    if hit.row is None:
        return None
    return float(hit.row["atm_iv"])


def trailing_return_composites(
    prices: pd.DataFrame,
    as_of: pd.Timestamp,
    *,
    lookback_trading_days: int = 63,
    universe: Iterable[str] = PHASE1_OPTIONABLE_ETFS,
) -> dict[str, float]:
    """
    Documented stand-in for weekly factor composites: z-score of trailing
    ~3M total return across Phase 1 names using only prices ≤ as_of.
    """
    as_of = pd.Timestamp(as_of).normalize()
    hist = prices.loc[:as_of]
    if hist.empty or len(hist) < lookback_trading_days + 1:
        return {}
    window = hist.iloc[-(lookback_trading_days + 1) :]
    rets: dict[str, float] = {}
    for t in universe:
        t = str(t).upper()
        if t not in window.columns:
            continue
        s = window[t].dropna()
        if len(s) < lookback_trading_days // 2:
            continue
        r = float(s.iloc[-1] / s.iloc[0] - 1.0)
        if np.isfinite(r):
            rets[t] = r
    return normalize_phase1_composites(rets, universe=universe)


def _otm_pct_for_delta(abs_delta: float) -> float:
    if abs_delta >= 0.22:
        return float(getattr(config, "OPTIONS_BACKTEST_OTM_PCT_25D", 0.045))
    return float(getattr(config, "OPTIONS_BACKTEST_OTM_PCT_18D", 0.065))


def _bs_put(
    spot: float,
    strike: float,
    t_years: float,
    iv: float,
    *,
    rate: float = 0.0,
    dividend_yield: float = 0.0,
) -> float:
    return float(
        black_scholes_price(
            spot, strike, t_years, rate, iv, "put", dividend_yield=dividend_yield
        )
    )


def _bs_call(
    spot: float,
    strike: float,
    t_years: float,
    iv: float,
    *,
    rate: float = 0.0,
    dividend_yield: float = 0.0,
) -> float:
    return float(
        black_scholes_price(
            spot, strike, t_years, rate, iv, "call", dividend_yield=dividend_yield
        )
    )


def approximate_structure_value(
    structure: Structure,
    spot: float,
    iv: float,
    *,
    width: float,
    short_delta: float,
    dte: float,
    rate: float = 0.0,
    dividend_yield: float = 0.0,
) -> Optional[float]:
    """
    Mark of the short credit package as a *debit to close* (positive = costs money).
    At entry, credit received ≈ this value under the same model.
    """
    if structure in {"skip_low_iv", "skip_kill_switch"}:
        return None
    if spot <= 0 or iv <= 0 or width <= 0 or dte <= 0:
        return None
    t = max(float(dte), 1.0) / 365.0
    otm = _otm_pct_for_delta(short_delta)
    value = 0.0
    if structure in {"bull_put_spread", "iron_condor"}:
        short_k = spot * (1.0 - otm)
        long_k = short_k - width
        if long_k <= 0:
            return None
        value += _bs_put(
            spot, short_k, t, iv, rate=rate, dividend_yield=dividend_yield
        ) - _bs_put(spot, long_k, t, iv, rate=rate, dividend_yield=dividend_yield)
    if structure in {"bear_call_spread", "iron_condor"}:
        short_k = spot * (1.0 + otm)
        long_k = short_k + width
        value += _bs_call(
            spot, short_k, t, iv, rate=rate, dividend_yield=dividend_yield
        ) - _bs_call(spot, long_k, t, iv, rate=rate, dividend_yield=dividend_yield)
    if value <= 0 or not np.isfinite(value):
        return None
    return float(value)


def _intrinsic_close_cost(
    structure: Structure,
    spot: float,
    *,
    width: float,
    short_delta: float,
    entry_spot: float,
) -> float:
    """Expiry intrinsic cost to close (max(0, intrinsic package))."""
    otm = _otm_pct_for_delta(short_delta)
    cost = 0.0
    if structure in {"bull_put_spread", "iron_condor"}:
        short_k = entry_spot * (1.0 - otm)
        long_k = short_k - width
        # Short put payoff to us is -max(K-S,0); long put +max(K-S,0)
        short_pay = max(short_k - spot, 0.0)
        long_pay = max(long_k - spot, 0.0)
        cost += max(short_pay - long_pay, 0.0)
    if structure in {"bear_call_spread", "iron_condor"}:
        short_k = entry_spot * (1.0 + otm)
        long_k = short_k + width
        short_pay = max(spot - short_k, 0.0)
        long_pay = max(spot - long_k, 0.0)
        cost += max(short_pay - long_pay, 0.0)
    return float(min(cost, width * (2 if structure == "iron_condor" else 1)))


def simulate_credit_trade(
    structure: Structure,
    entry_date: pd.Timestamp,
    entry_spot: float,
    entry_iv: float,
    price_path: pd.Series,
    iv_history: pd.DataFrame,
    ticker: str,
    *,
    short_delta: float,
    hold_dte: Optional[int] = None,
    fill_fraction: Optional[float] = None,
    capital_budget: Optional[float] = None,
    sector_margin_used_usd: float = 0.0,
    profit_take_pct: Optional[float] = None,
    stop_multiple: Optional[float] = None,
) -> Optional[SleeveTradeResult]:
    if structure in {"skip_low_iv", "skip_kill_switch"}:
        return None
    hold_dte = int(
        hold_dte
        if hold_dte is not None
        else getattr(config, "OPTIONS_BACKTEST_HOLD_DTE", 37)
    )
    fill_fraction = float(
        fill_fraction
        if fill_fraction is not None
        else getattr(config, "OPTIONS_FILL_CREDIT_FRACTION", 0.92)
    )
    profit_take = float(
        profit_take_pct
        if profit_take_pct is not None
        else getattr(config, "OPTIONS_PROFIT_TAKE_PCT", 0.50)
    )
    stop_mult = float(
        stop_multiple
        if stop_multiple is not None
        else getattr(config, "OPTIONS_STOP_MULTIPLE", 2.0)
    )
    # Match production propose path: name cap ∩ remaining sector capacity ∩ sleeve.
    if capital_budget is None:
        budget = per_trade_margin_budget_usd(
            sector_margin_used_usd=sector_margin_used_usd,
        )
    else:
        budget = float(capital_budget)

    entry_date = pd.Timestamp(entry_date).normalize()
    entry_iv_hit = resolve_iv_on_or_before(iv_history, ticker, entry_date)
    if entry_iv_hit.row is None:
        return None
    entry_rate, entry_q = _mark_rate_and_div(entry_iv_hit.row)

    width = preferred_width(ticker, entry_spot)
    credit_est = estimate_backtest_entry_credit(
        structure,
        spot=entry_spot,
        iv=entry_iv,
        width=width,
        short_delta=short_delta,
        dte=hold_dte,
        iv_row=entry_iv_hit.row,
        rate=entry_rate,
        dividend_yield=entry_q,
        fill_fraction=fill_fraction,
    )
    if credit_est is None or credit_est.credit <= 0:
        return None
    credit = credit_est.credit
    mid_credit = credit_est.mid_credit
    entry_pricing_mode = credit_est.entry_pricing_mode

    max_loss_per = max(width - credit, 0.01) * 100.0
    if structure == "iron_condor":
        # Two wings; budget against wider of the two (same width each side here).
        max_loss_per = max(width - credit / 2.0, 0.01) * 100.0
    qty = int(budget // max_loss_per)
    qty = max(min(qty, 5), 0)
    if qty < 1:
        return None

    expiry = entry_date + pd.Timedelta(days=hold_dte)
    path = price_path.loc[(price_path.index > entry_date) & (price_path.index <= expiry)]
    if path.empty:
        return None

    tp_level = credit * (1.0 - profit_take)  # debit to close at 50% profit
    stop_level = credit * stop_mult

    exit_date = path.index[-1]
    exit_reason: ExitReason = "expiry"
    close_cost = credit  # fallback
    exit_pricing_mode = entry_pricing_mode
    stale_iv_mark_days = 0
    last_mark = mid_credit
    last_mark_mode = entry_pricing_mode

    for dt, spot in path.items():
        remaining = max((expiry - pd.Timestamp(dt)).days, 0)
        if remaining <= 0:
            close_cost = _intrinsic_close_cost(
                structure,
                float(spot),
                width=width,
                short_delta=short_delta,
                entry_spot=entry_spot,
            )
            exit_date = pd.Timestamp(dt)
            exit_reason = "expiry"
            exit_pricing_mode = "mid_fallback"
            break
        iv_hit = resolve_iv_on_or_before(iv_history, ticker, pd.Timestamp(dt))
        if iv_hit.miss_reason == "stale":
            stale_iv_mark_days += 1
            mark = last_mark
            mark_mode = last_mark_mode
        elif iv_hit.row is None:
            continue
        else:
            mark_rate, mark_q = _mark_rate_and_div(iv_hit.row)
            mark_bs = approximate_structure_value(
                structure,
                float(spot),
                float(iv_hit.row["atm_iv"]),
                width=width,
                short_delta=short_delta,
                dte=remaining,
                rate=mark_rate,
                dividend_yield=mark_q,
            )
            mark_cons, mode = conservative_debit_to_close(
                structure,
                spot=float(spot),
                iv=float(iv_hit.row["atm_iv"]),
                width=width,
                short_delta=short_delta,
                dte=remaining,
                iv_row=iv_hit.row,
                rate=mark_rate,
                dividend_yield=mark_q,
            )
            if mark_cons is not None and mark_cons > 0:
                mark = mark_cons
                mark_mode = mode
            else:
                mark = mark_bs
                mark_mode = "mid_fallback"
        if mark is None:
            continue
        last_mark = mark
        last_mark_mode = mark_mode
        if mark <= tp_level:
            close_cost = mark
            exit_date = pd.Timestamp(dt)
            exit_reason = "take_profit"
            exit_pricing_mode = mark_mode
            break
        if mark >= stop_level:
            close_cost = mark
            exit_date = pd.Timestamp(dt)
            exit_reason = "stop"
            exit_pricing_mode = mark_mode
            break
    else:
        # Finished path without break — settle last day
        last_dt = path.index[-1]
        last_spot = float(path.iloc[-1])
        remaining = max((expiry - pd.Timestamp(last_dt)).days, 0)
        if remaining <= 1:
            close_cost = _intrinsic_close_cost(
                structure,
                last_spot,
                width=width,
                short_delta=short_delta,
                entry_spot=entry_spot,
            )
            exit_reason = "expiry"
            exit_pricing_mode = "mid_fallback"
        else:
            iv_hit = resolve_iv_on_or_before(iv_history, ticker, pd.Timestamp(last_dt))
            if iv_hit.miss_reason == "stale":
                stale_iv_mark_days += 1
                mark = last_mark
                mark_mode = last_mark_mode
            elif iv_hit.row is not None:
                mark_rate, mark_q = _mark_rate_and_div(iv_hit.row)
                mark_bs = approximate_structure_value(
                    structure,
                    last_spot,
                    float(iv_hit.row["atm_iv"]),
                    width=width,
                    short_delta=short_delta,
                    dte=max(remaining, 1),
                    rate=mark_rate,
                    dividend_yield=mark_q,
                )
                mark_cons, mode = conservative_debit_to_close(
                    structure,
                    spot=last_spot,
                    iv=float(iv_hit.row["atm_iv"]),
                    width=width,
                    short_delta=short_delta,
                    dte=max(remaining, 1),
                    iv_row=iv_hit.row,
                    rate=mark_rate,
                    dividend_yield=mark_q,
                )
                if mark_cons is not None and mark_cons > 0:
                    mark = mark_cons
                    mark_mode = mode
                else:
                    mark = mark_bs
                    mark_mode = "mid_fallback"
            else:
                mark = last_mark
                mark_mode = last_mark_mode
            close_cost = mark if mark is not None else credit
            exit_reason = "expiry"
            exit_pricing_mode = mark_mode
        exit_date = pd.Timestamp(last_dt)

    fees_usd = options_round_trip_fees_usd(structure, qty)
    pnl_per = (credit - float(close_cost)) * 100.0
    pnl = pnl_per * qty - fees_usd
    return SleeveTradeResult(
        entry_date=entry_date,
        exit_date=pd.Timestamp(exit_date).normalize(),
        ticker=ticker.upper(),
        structure=structure,
        iv_rank=float("nan"),
        composite=float("nan"),
        credit=float(credit),
        width=float(width),
        qty=qty,
        pnl_usd=float(pnl),
        exit_reason=exit_reason,
        max_loss_usd=float(max_loss_per * qty),
        stale_iv_mark_days=stale_iv_mark_days,
        entry_pricing_mode=entry_pricing_mode,
        exit_pricing_mode=exit_pricing_mode,
        fees_usd=float(fees_usd),
        entry_spot=float(entry_spot),
        short_delta=float(short_delta),
    )


def _month_ends(dates: pd.DatetimeIndex) -> list[pd.Timestamp]:
    s = pd.Series(1, index=pd.DatetimeIndex(dates).normalize()).sort_index()
    # last available session per calendar month
    grouped = s.groupby([s.index.year, s.index.month]).apply(lambda x: x.index.max())
    return [pd.Timestamp(x).normalize() for x in grouped.tolist()]


def run_options_sleeve_backtest(
    iv_history: pd.DataFrame,
    prices: pd.DataFrame,
    *,
    start: Optional[str] = None,
    end: Optional[str] = None,
    universe: Iterable[str] = PHASE1_OPTIONABLE_ETFS,
    mode: Literal["phase1", "always_skip", "naive_short_put"] = "phase1",
    kill_switch_active: bool = False,
    capital_usd: Optional[float] = None,
    regime_gate: Optional[RegimeGate] = None,
) -> SleeveBacktestResult:
    """
    Monthly entry loop over Phase 1 names.

    mode:
      - phase1: production Q1–Q4 map with IVR gate
      - always_skip: no trades (benchmark)
      - naive_short_put: always bull-put when IV+price exist (ignore IVR/composite)
    """
    # Default path: per-trade budget = min(name cap, remaining sector capacity,
    # options paper cap), matching propose_defined_risk_trade / simulate when
    # capital_budget is None. Explicit capital_usd overrides that formula.
    fixed_per_trade_budget: Optional[float]
    if capital_usd is None:
        fixed_per_trade_budget = None
    else:
        fixed_per_trade_budget = float(capital_usd)
    prices = prices.copy()
    prices.index = pd.to_datetime(prices.index).normalize()
    prices = prices.sort_index()

    iv_min = pd.Timestamp(iv_history["as_of_date"].min())
    iv_max = pd.Timestamp(iv_history["as_of_date"].max())
    start_ts = pd.Timestamp(start) if start else iv_min
    end_ts = pd.Timestamp(end) if end else iv_max
    trade_start = max(start_ts, iv_min)

    sessions = prices.index[(prices.index >= trade_start) & (prices.index <= end_ts)]
    entries = [d for d in _month_ends(sessions) if trade_start <= d <= end_ts]

    gate_label, enforce_ivr, ivr_floor = resolve_regime_gate(regime_gate)
    signal_ivr_min: Optional[float]
    if enforce_ivr:
        signal_ivr_min = ivr_floor
    else:
        signal_ivr_min = -1.0

    trades: list[SleeveTradeResult] = []
    ledger = _SkipLedger()
    # Open defined-risk margin by sector (ETF_CATEGORY_BY_TICKER); freed on exit.
    open_sector_margin: dict[str, float] = defaultdict(float)
    open_lots: list[tuple[pd.Timestamp, str, float]] = []
    for entry in entries:
        # Release margin for trades that have already exited by this entry date.
        still_open: list[tuple[pd.Timestamp, str, float]] = []
        for exit_dt, sector_key, margin in open_lots:
            if pd.Timestamp(exit_dt).normalize() <= pd.Timestamp(entry).normalize():
                open_sector_margin[sector_key] = max(
                    open_sector_margin[sector_key] - margin, 0.0
                )
            else:
                still_open.append((exit_dt, sector_key, margin))
        open_lots = still_open

        composites = trailing_return_composites(prices, entry, universe=universe)
        for ticker in universe:
            ticker = str(ticker).upper()
            if ticker not in prices.columns:
                continue
            spot_series = prices[ticker].dropna()
            if entry not in spot_series.index:
                # nearest prior close
                prior = spot_series.loc[:entry]
                if prior.empty:
                    continue
                spot = float(prior.iloc[-1])
                entry_eff = pd.Timestamp(prior.index[-1])
            else:
                spot = float(spot_series.loc[entry])
                entry_eff = entry

            iv_hit = resolve_iv_on_or_before(iv_history, ticker, entry_eff)
            if iv_hit.miss_reason == "stale":
                ledger.record(ticker, "stale_iv")
                continue
            if iv_hit.miss_reason == "missing" or iv_hit.row is None:
                ledger.record(ticker, "no_iv")
                continue
            iv = float(iv_hit.row["atm_iv"])
            ivr = point_in_time_ivr(iv_history, ticker, entry_eff)
            if ivr is None and mode == "phase1":
                ledger.record(ticker, "insufficient_ivr")
                continue

            if mode == "always_skip":
                ledger.record(ticker, "mode_skip")
                continue

            ivr_val = float(ivr) if ivr is not None else float("nan")
            if (
                enforce_ivr
                and mode != "always_skip"
                and ivr is not None
                and float(ivr) < ivr_floor
            ):
                ledger.record(ticker, "ivr_gate")
                continue

            if mode == "naive_short_put":
                structure: Structure = "bull_put_spread"
                short_delta = 0.25
                composite = 0.0
            else:
                composite = float(composites.get(ticker, 0.0))
                ivr_val = float(ivr)  # type: ignore[arg-type]
                signal = build_signal(
                    ticker,
                    composite,
                    ivr_val,
                    kill_switch_active=kill_switch_active,
                    ivr_min=signal_ivr_min,
                )
                if signal.structure == "skip_low_iv":
                    ledger.record(ticker, "ivr_gate")
                    continue
                if signal.structure == "skip_kill_switch":
                    ledger.record(ticker, signal.structure)
                    continue
                structure = signal.structure
                short_delta = signal.short_delta

            sector_key = etf_sector(ticker) or f"unknown:{ticker}"
            sector_used = float(open_sector_margin.get(sector_key, 0.0))
            if fixed_per_trade_budget is None:
                # Same formula as propose / simulate when capital_budget is None.
                per_trade_budget = per_trade_margin_budget_usd(
                    sector_margin_used_usd=sector_used,
                )
            else:
                per_trade_budget = fixed_per_trade_budget

            result = simulate_credit_trade(
                structure,
                entry_eff,
                spot,
                float(iv),
                spot_series,
                iv_history,
                ticker,
                short_delta=short_delta,
                capital_budget=per_trade_budget,
            )
            if result is None:
                ledger.record(ticker, "simulate_failed")
                continue
            if result.stale_iv_mark_days:
                ledger.record(
                    ticker, "stale_iv_mark_days", result.stale_iv_mark_days
                )
            open_sector_margin[sector_key] = sector_used + float(result.max_loss_usd)
            open_lots.append(
                (pd.Timestamp(result.exit_date).normalize(), sector_key, float(result.max_loss_usd))
            )
            trades.append(
                SleeveTradeResult(
                    entry_date=result.entry_date,
                    exit_date=result.exit_date,
                    ticker=result.ticker,
                    structure=result.structure,
                    iv_rank=ivr_val,
                    composite=composite if mode != "naive_short_put" else float("nan"),
                    credit=result.credit,
                    width=result.width,
                    qty=result.qty,
                    pnl_usd=result.pnl_usd,
                    exit_reason=result.exit_reason,
                    max_loss_usd=result.max_loss_usd,
                    stale_iv_mark_days=result.stale_iv_mark_days,
                    entry_pricing_mode=result.entry_pricing_mode,
                    exit_pricing_mode=result.exit_pricing_mode,
                    fees_usd=result.fees_usd,
                    entry_spot=result.entry_spot,
                    short_delta=result.short_delta,
                )
            )

    skip_by_reason, skip_by_ticker = ledger.as_result_maps()
    columns = [
        "entry_date",
        "exit_date",
        "ticker",
        "structure",
        "iv_rank",
        "composite",
        "credit",
        "width",
        "qty",
        "pnl_usd",
        "exit_reason",
        "max_loss_usd",
        "stale_iv_mark_days",
        "entry_pricing_mode",
        "exit_pricing_mode",
        "fees_usd",
        "entry_spot",
        "short_delta",
    ]
    if not trades:
        return SleeveBacktestResult(
            trades=pd.DataFrame(columns=columns),
            skips_by_reason=skip_by_reason,
            skips_by_ticker=skip_by_ticker,
        )
    return SleeveBacktestResult(
        trades=pd.DataFrame([t.__dict__ for t in trades]),
        skips_by_reason=skip_by_reason,
        skips_by_ticker=skip_by_ticker,
    )


def summarize_sleeve_runs(
    runs: dict[str, pd.DataFrame],
    *,
    capital_usd: float,
    spy_prices: Optional[pd.Series] = None,
    start: Optional[pd.Timestamp] = None,
    end: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """Compare strategy modes + risk-matched SPY hold on options capital."""
    rows = []
    for name, df in runs.items():
        pnl = float(df["pnl_usd"].sum()) if not df.empty else 0.0
        n = int(len(df))
        wins = int((df["pnl_usd"] > 0).sum()) if n else 0
        rows.append(
            {
                "strategy": name,
                "n_trades": n,
                "total_pnl_usd": pnl,
                "return_on_sleeve_capital": pnl / capital_usd if capital_usd else 0.0,
                "win_rate": (wins / n) if n else float("nan"),
                "avg_pnl_per_trade": (pnl / n) if n else 0.0,
            }
        )

    if spy_prices is not None and start is not None and end is not None:
        s = spy_prices.dropna().sort_index()
        s = s.loc[(s.index >= start) & (s.index <= end)]
        if len(s) >= 2:
            spy_ret = float(s.iloc[-1] / s.iloc[0] - 1.0)
            rows.append(
                {
                    "strategy": "risk_matched_spy_hold",
                    "n_trades": 0,
                    "total_pnl_usd": spy_ret * capital_usd,
                    "return_on_sleeve_capital": spy_ret,
                    "win_rate": float("nan"),
                    "avg_pnl_per_trade": float("nan"),
                }
            )
    return pd.DataFrame(rows)
