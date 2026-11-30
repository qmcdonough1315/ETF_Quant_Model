"""
Databento OPRA → option_iv_history bootstrap (cost-aware).

Goal: stay under the signup free-credit budget (~$125) while building daily
ATM ~30 DTE IV rows compatible with `option_iv_history`.

Recommended path (default):
  schema=cbbo-1m, stype_in=parent, symbols=SPY.OPT / QQQ.OPT / …,
  **EOD window only** (last ~10 minutes of the regular session) as the NBBO
  snapshot used for IV. Full-session CBBO-1s/1m for entire chains is usually
  far too large for $125.

Published OPRA usage-based rates (pay-as-you-go, approx — confirm on
databento.com/pricing). Actual billed size comes from metadata.get_cost when
DATABENTO_API_KEY is set.
"""

from __future__ import annotations

import os
import re
import time as time_mod
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable, Optional
from zoneinfo import ZoneInfo

import pandas as pd

from modules.black_scholes_iv import mid_price
from modules.dividend_yield import DividendYield, resolve_dividend_yield
from modules.options_sleeve import PHASE1_OPTIONABLE_ETFS
from modules.thetadata_iv_bootstrap import (
    AtmIvRow,
    load_iv_pricing_inputs,
    pick_atm_iv_for_day,
    rows_to_frame,
    stamp_atm_row,
    upsert_supabase,
    write_artifact,
)


DATASET = "OPRA.PILLAR"
SOURCE = "databento_cbbo"
ET = ZoneInfo("America/New_York")
DEFAULT_BUDGET_USD = 125.0
DEFAULT_START = date(2019, 11, 10)
DEFAULT_END = date(2025, 11, 10)
# Last 10 minutes of RTH — EOD NBBO proxy (aligns to Databento 10-minute cost boundaries).
EOD_START_ET = time(15, 50)
EOD_END_ET = time(16, 0)
# Cash session closes 16:00 ET. A backwards fill that targets "today" before
# 16:15 spends a get_cost on a session that has not settled yet.
SESSION_READY_ET = time(16, 15)
# Preflight get_cost is retried, then the backwards run stops. Skipping the
# day would leave a silent hole between newer and older history.
COST_ATTEMPTS = 3
COST_BACKOFF_BASE_SEC = 1.0

# Approximate pay-as-you-go $/GB (OPRA). Used only for offline heuristics.
SCHEMA_USD_PER_GB = {
    "cmbp-1": 0.16,
    "cbbo-1m": 2.00,
    "cbbo-1s": 2.00,
    "definition": 5.00,
    "statistics": 11.00,
    "trades": 280.00,
    "ohlcv-1d": 600.00,
}

OCC_RE = re.compile(
    r"^(?P<root>\S+)\s+(?P<yy>\d{2})(?P<mm>\d{2})(?P<dd>\d{2})"
    r"(?P<cp>[CP])(?P<strike>\d{8})$"
)


@dataclass(frozen=True)
class CostLine:
    label: str
    schema: str
    mode: str  # "eod_window" | "full_session" | "definition"
    tickers: tuple[str, ...]
    start: date
    end: date
    cost_usd: Optional[float]
    method: str  # "get_cost" | "heuristic"
    note: str = ""


def parent_symbol(ticker: str) -> str:
    return f"{str(ticker).upper()}.OPT"


def trading_days(start: date, end: date) -> list[date]:
    """Weekday calendar proxy (no exchange-holiday calendar).

    Good enough for cost sizing. Live pulls must not price a holiday: a weekday
    with no spot close is skipped before ``get_cost_usd``. See
    :func:`tickers_with_spot`.
    """
    out: list[date] = []
    cur = start
    while cur <= end:
        if cur.weekday() < 5:
            out.append(cur)
        cur += timedelta(days=1)
    return out


def spot_on_day(spots: dict[date, float], day: date) -> Optional[float]:
    """Close on ``day``, or None when the underlying did not trade.

    ``trading_days`` includes market holidays. A missing, non-positive, or
    non-finite close is that holiday signal: callers must not call
    ``get_cost_usd`` for the day.
    """
    px = spots.get(day)
    if px is None:
        return None
    try:
        value = float(px)
    except (TypeError, ValueError):
        return None
    # NaN compares unequal to itself. Reject it and non-positive / infinite prints.
    if value != value or value <= 0 or value == float("inf"):
        return None
    return value


def tickers_with_spot(
    day: date,
    tickers: Iterable[str],
    spots_by_ticker: dict[str, dict[date, float]],
) -> list[str]:
    """Tickers with a traded spot on ``day``, in ``tickers`` order.

    Holidays drop out here so the backwards fill does not spend a ``get_cost``
    on a session that never opened.
    """
    return [
        ticker
        for ticker in tickers
        if spot_on_day(spots_by_ticker.get(ticker) or {}, day) is not None
    ]


def eod_window_bounds(day: date) -> tuple[datetime, datetime]:
    start = datetime.combine(day, EOD_START_ET, tzinfo=ET)
    end = datetime.combine(day, EOD_END_ET, tzinfo=ET)
    return start, end


def parse_occ_symbol(symbol: str) -> Optional[dict[str, Any]]:
    m = OCC_RE.match(str(symbol).strip())
    if not m:
        return None
    yy, mm, dd = int(m.group("yy")), int(m.group("mm")), int(m.group("dd"))
    year = 2000 + yy
    strike = int(m.group("strike")) / 1000.0
    return {
        "root": m.group("root").upper(),
        "expiration": date(year, mm, dd),
        "right": "call" if m.group("cp") == "C" else "put",
        "strike": strike,
    }


def _client(api_key: Optional[str] = None):
    import databento as db

    key = api_key or os.environ.get("DATABENTO_API_KEY")
    if not key:
        raise RuntimeError(
            "DATABENTO_API_KEY is not set. Export it to call get_cost / download."
        )
    return db.Historical(key)


def get_cost_usd(
    *,
    schema: str,
    symbols: list[str],
    start: datetime | date | str,
    end: datetime | date | str,
    stype_in: str = "parent",
    api_key: Optional[str] = None,
) -> float:
    client = _client(api_key)
    return float(
        client.metadata.get_cost(
            dataset=DATASET,
            schema=schema,
            symbols=symbols,
            stype_in=stype_in,
            start=start,
            end=end,
        )
    )


def get_cost_usd_retrying(
    *,
    schema: str,
    symbols: list[str],
    start: datetime | date | str,
    end: datetime | date | str,
    stype_in: str = "parent",
    api_key: Optional[str] = None,
    attempts: int = COST_ATTEMPTS,
    sleep: Optional[Callable[[float], None]] = None,
    backoff_base: float = COST_BACKOFF_BASE_SEC,
) -> float:
    """Call :func:`get_cost_usd`, retrying with exponential backoff.

    After the nth failed attempt, sleeps ``backoff_base * 2**(n-1)`` seconds
    (1s, then 2s, by default) and tries again, up to ``attempts`` calls.
    ``sleep`` is injectable so tests can record the delays without waiting.
    The last exception is re-raised when every attempt fails.
    """
    sleeper = sleep or time_mod.sleep
    last_exc: Optional[BaseException] = None
    for attempt in range(1, attempts + 1):
        try:
            return get_cost_usd(
                schema=schema,
                symbols=symbols,
                start=start,
                end=end,
                stype_in=stype_in,
                api_key=api_key,
            )
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt >= attempts:
                break
            sleeper(backoff_base * (2 ** (attempt - 1)))
    if last_exc is None:
        raise RuntimeError("get_cost_usd failed without an exception")
    raise last_exc


def heuristic_eod_cbbo_cost(
    tickers: Iterable[str],
    start: date,
    end: date,
    *,
    schema: str = "cbbo-1m",
    gb_per_ticker_day: float = 0.004,
) -> float:
    """
    Rough offline size model for parent-chain EOD windows.

    Default 0.004 GB/ticker/day is a conservative placeholder for cbbo-1m over
    ~10 minutes of a liquid ETF option chain. Replace with get_cost when keyed.
    """
    days = len(trading_days(start, end))
    n = len(list(tickers))
    rate = float(SCHEMA_USD_PER_GB.get(schema, 2.0))
    return days * n * gb_per_ticker_day * rate


def heuristic_full_session_cbbo_cost(
    tickers: Iterable[str],
    start: date,
    end: date,
    *,
    schema: str = "cbbo-1m",
    # ~6.5h session / 10m ≈ 39× an EOD window if density were uniform (it isn't;
    # open is denser). Use 50× as a cautious multiplier for budgeting.
    session_multiple: float = 50.0,
    gb_per_ticker_day_eod: float = 0.004,
) -> float:
    return heuristic_eod_cbbo_cost(
        tickers, start, end, schema=schema, gb_per_ticker_day=gb_per_ticker_day_eod
    ) * session_multiple


def estimate_cost_report(
    tickers: Iterable[str] = PHASE1_OPTIONABLE_ETFS,
    *,
    start: date = DEFAULT_START,
    end: date = DEFAULT_END,
    budget_usd: float = DEFAULT_BUDGET_USD,
    sample_week_start: Optional[date] = None,
    api_key: Optional[str] = None,
) -> dict[str, Any]:
    """
    Build a cost matrix: EOD CBBO-1m vs full-session CBBO-1m vs definition.

    When DATABENTO_API_KEY is available, calibrate heuristics from a 5-trading-day
    get_cost sample on SPY.OPT (or the first ticker).
    """
    tickers_t = tuple(str(t).upper() for t in tickers)
    days = trading_days(start, end)
    n_days = len(days)
    sample_start = sample_week_start or date(2024, 8, 5)
    # Align sample to a Mon–Fri block inside the window when possible.
    if sample_start < start:
        sample_start = start
    sample_days = trading_days(sample_start, sample_start + timedelta(days=10))[:5]
    if not sample_days:
        sample_days = days[:5]

    calibrated_eod_gb_per_ticker_day: Optional[float] = None
    sample_lines: list[dict[str, Any]] = []
    method = "heuristic"

    key = api_key or os.environ.get("DATABENTO_API_KEY")
    if key and sample_days:
        try:
            # Continuous EOD windows aren't one request — cost one full RTH day of
            # cbbo-1m for SPY.OPT, then scale: EOD≈10m/390m of session.
            probe_day = sample_days[0]
            rth_start = datetime.combine(probe_day, time(9, 30), tzinfo=ET)
            rth_end = datetime.combine(probe_day, time(16, 0), tzinfo=ET)
            eod_start, eod_end = eod_window_bounds(probe_day)
            sym = [parent_symbol(tickers_t[0])]
            cost_full = get_cost_usd(
                schema="cbbo-1m", symbols=sym, start=rth_start, end=rth_end, api_key=key
            )
            cost_eod = get_cost_usd(
                schema="cbbo-1m", symbols=sym, start=eod_start, end=eod_end, api_key=key
            )
            rate = SCHEMA_USD_PER_GB["cbbo-1m"]
            gb_eod = cost_eod / rate if rate else None
            calibrated_eod_gb_per_ticker_day = gb_eod
            sample_lines.append(
                {
                    "ticker": tickers_t[0],
                    "day": probe_day.isoformat(),
                    "cbbo_1m_full_rth_usd": cost_full,
                    "cbbo_1m_eod_10m_usd": cost_eod,
                    "implied_eod_gb": gb_eod,
                }
            )
            method = "get_cost_calibrated"
        except Exception as exc:  # noqa: BLE001
            sample_lines.append({"error": str(exc)})

    gb_day = calibrated_eod_gb_per_ticker_day or 0.004
    eod_cost = heuristic_eod_cbbo_cost(
        tickers_t, start, end, gb_per_ticker_day=gb_day
    )
    full_cost = heuristic_full_session_cbbo_cost(
        tickers_t, start, end, gb_per_ticker_day_eod=gb_day
    )
    # definition for parent chains — typically small vs CBBO
    def_cost = n_days * len(tickers_t) * 0.00005 * SCHEMA_USD_PER_GB["definition"]

    lines = [
        CostLine(
            label="EOD NBBO (cbbo-1m, 15:50–16:00 ET)",
            schema="cbbo-1m",
            mode="eod_window",
            tickers=tickers_t,
            start=start,
            end=end,
            cost_usd=eod_cost,
            method=method,
            note="Recommended for option_iv_history ATM IV bootstrap.",
        ),
        CostLine(
            label="Full RTH NBBO (cbbo-1m, 09:30–16:00 ET)",
            schema="cbbo-1m",
            mode="full_session",
            tickers=tickers_t,
            start=start,
            end=end,
            cost_usd=full_cost,
            method=method,
            note="All intraday minute BBO snapshots — usually exceeds $125 for 14 ETF chains × 6y.",
        ),
        CostLine(
            label="Instrument definitions",
            schema="definition",
            mode="definition",
            tickers=tickers_t,
            start=start,
            end=end,
            cost_usd=def_cost,
            method="heuristic",
            note="Needed to map instrument ids; cheap relative to CBBO.",
        ),
    ]

    fits_budget = {
        line.label: (line.cost_usd is not None and line.cost_usd <= budget_usd)
        for line in lines
    }

    # Budget packs: concrete scopes that (heuristically) fit free credits.
    packs: list[dict[str, Any]] = []
    core3 = ("SPY", "QQQ", "IWM")
    core_cost = heuristic_eod_cbbo_cost(core3, start, end, gb_per_ticker_day=gb_day)
    packs.append(
        {
            "name": "core3_full_history",
            "tickers": list(core3),
            "start": start.isoformat(),
            "end": end.isoformat(),
            "cost_usd": core_cost,
            "fits_budget": core_cost <= budget_usd,
            "note": "Liquid index ETFs only — best first pull under free credits.",
        }
    )
    # Greedy prefix of Phase 1 list for the full window.
    prefix_fit = []
    running = 0.0
    per_ticker = eod_cost / max(len(tickers_t), 1)
    for t in tickers_t:
        if running + per_ticker <= budget_usd:
            prefix_fit.append(t)
            running += per_ticker
        else:
            break
    if prefix_fit:
        packs.append(
            {
                "name": "phase1_prefix_full_history",
                "tickers": prefix_fit,
                "start": start.isoformat(),
                "end": end.isoformat(),
                "cost_usd": running,
                "fits_budget": True,
                "note": f"First {len(prefix_fit)} of Phase 1 order for the full window.",
            }
        )
    # Shorten calendar for all requested tickers until under budget.
    if eod_cost > budget_usd and n_days > 0:
        max_days = max(1, int(budget_usd / (eod_cost / n_days)))
        # Walk back from end by weekdays.
        subset_days = days[-max_days:]
        pack_start = subset_days[0]
        pack_cost = heuristic_eod_cbbo_cost(
            tickers_t, pack_start, end, gb_per_ticker_day=gb_day
        )
        packs.append(
            {
                "name": "all_tickers_recent_window",
                "tickers": list(tickers_t),
                "start": pack_start.isoformat(),
                "end": end.isoformat(),
                "cost_usd": pack_cost,
                "fits_budget": pack_cost <= budget_usd,
                "note": (
                    f"~{max_days} weekdays ending {end.isoformat()} "
                    "so full Phase 1 chain set fits the budget."
                ),
            }
        )

    if fits_budget[lines[0].label]:
        recommendation = (
            "Pull EOD cbbo-1m windows only (15:50–16:00 ET); skip full-session CBBO."
        )
    else:
        recommendation = (
            "Full Phase 1 × full history EOD estimate exceeds budget — "
            "use a budget pack (core3 or recent window) and calibrate with get_cost."
        )

    return {
        "dataset": DATASET,
        "budget_usd": budget_usd,
        "window": {"start": start.isoformat(), "end": end.isoformat(), "n_weekdays": n_days},
        "tickers": list(tickers_t),
        "calibration": {
            "method": method,
            "eod_gb_per_ticker_day": gb_day,
            "sample": sample_lines,
        },
        "lines": [
            {
                "label": ln.label,
                "schema": ln.schema,
                "mode": ln.mode,
                "cost_usd": ln.cost_usd,
                "fits_budget": fits_budget[ln.label],
                "method": ln.method,
                "note": ln.note,
            }
            for ln in lines
        ],
        "budget_packs": packs,
        "recommendation": recommendation,
        "schema_rates_usd_per_gb": SCHEMA_USD_PER_GB,
    }


def render_cost_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Databento → option_iv_history cost estimate",
        "",
        f"- Dataset: `{report['dataset']}`",
        f"- Window: `{report['window']['start']}` → `{report['window']['end']}` "
        f"({report['window']['n_weekdays']} weekdays)",
        f"- Tickers ({len(report['tickers'])}): {', '.join(report['tickers'])}",
        f"- Budget: ${report['budget_usd']:.2f} free credits",
        f"- Calibration: `{report['calibration']['method']}` "
        f"(eod_gb/ticker/day≈{report['calibration']['eod_gb_per_ticker_day']:.6f})",
        "",
        "## Scenarios",
        "",
        "| Scenario | Schema | Est. cost | Fits $125? | Note |",
        "|---|---|---:|:---:|---|",
    ]
    for row in report["lines"]:
        cost = row["cost_usd"]
        cost_s = "—" if cost is None else f"${cost:,.2f}"
        fit = "yes" if row["fits_budget"] else "no"
        lines.append(
            f"| {row['label']} | `{row['schema']}` | {cost_s} | {fit} | {row['note']} |"
        )
    packs = report.get("budget_packs") or []
    if packs:
        lines.extend(
            [
                "",
                "## Budget packs (heuristic, under free credits)",
                "",
                "| Pack | Tickers | Window | Est. cost | Fits? | Note |",
                "|---|---|---|---:|:---:|---|",
            ]
        )
        for p in packs:
            cost = p.get("cost_usd")
            cost_s = "—" if cost is None else f"${cost:,.2f}"
            fit = "yes" if p.get("fits_budget") else "no"
            tickers = ", ".join(p.get("tickers") or [])
            lines.append(
                f"| `{p.get('name')}` | {tickers} | `{p.get('start')}` → `{p.get('end')}` "
                f"| {cost_s} | {fit} | {p.get('note', '')} |"
            )

    lines.extend(
        [
            "",
            f"**Recommendation:** {report['recommendation']}",
            "",
            "## Notes",
            "",
            "- There is no `cbbo-1d` on OPRA; EOD NBBO is approximated with `cbbo-1m` in the last 10 minutes of RTH.",
            "- `ohlcv-1d` is ~$600/GB — a poor fit for free credits if you need many chain symbols.",
            "- Parent symbology (`SPY.OPT`) pulls the **full chain**; we reduce to ATM ~30 DTE locally for `option_iv_history`.",
            "- Always run `metadata.get_cost` before a live download; heuristics can be off on quiet/busy names.",
            "- Live pull: `DATABENTO_API_KEY` + `scripts/run_databento_iv_bootstrap.py` (budget gate; day-by-day get_cost).",
            "",
        ]
    )
    return "\n".join(lines)


def cbbo_df_to_option_day(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse a CBBO frame to one bid/ask row per OCC symbol (last snapshot)."""
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if "symbol" not in out.columns:
        return pd.DataFrame()
    # Prefer last snapshot per symbol in the EOD window.
    if isinstance(out.index, pd.DatetimeIndex):
        out = out.sort_index()
    out = out.groupby("symbol", as_index=False).tail(1)
    rows = []
    for r in out.itertuples(index=False):
        parsed = parse_occ_symbol(getattr(r, "symbol"))
        if not parsed:
            continue
        bid = getattr(r, "bid_px_00", None)
        ask = getattr(r, "ask_px_00", None)
        rows.append(
            {
                "expiration": parsed["expiration"],
                "right": parsed["right"],
                "strike": parsed["strike"],
                "bid": bid,
                "ask": ask,
                "close": mid_price(
                    float(bid) if bid is not None and pd.notna(bid) else None,
                    float(ask) if ask is not None and pd.notna(ask) else None,
                    None,
                ),
            }
        )
    return pd.DataFrame(rows)


def spot_from_yfinance(ticker: str, start: date, end: date) -> dict[date, float]:
    """
    Daily unadjusted closes for matching option strikes / NBBO quotes.

    Option strikes and OPRA bid/ask are denominated in actual traded (raw)
    underlying prices. Using yfinance ``auto_adjust=True`` (or ``Adj Close``)
    back-adjusts for splits/dividends and can pick the wrong ATM strike or
    imply nonsense IVs on ex-div / post-split history. Request
    ``auto_adjust=False`` and read the ``Close`` column — not ``Adj Close``.
    """
    import yfinance as yf

    raw = yf.download(
        ticker,
        start=start.isoformat(),
        end=(end + timedelta(days=3)).isoformat(),
        interval="1d",
        auto_adjust=False,
        progress=False,
    )
    if raw is None or len(raw) == 0:
        return {}
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"][ticker] if ticker in raw["Close"].columns else raw["Close"].iloc[:, 0]
    else:
        close = raw["Close"]
    out: dict[date, float] = {}
    for ts, px in close.dropna().items():
        out[pd.Timestamp(ts).date()] = float(px)
    return out


def latest_weekday(
    as_of: Optional[date] = None,
    *,
    now: Optional[datetime] = None,
) -> date:
    """Most recent Mon–Fri on or before as_of (default: today in America/New_York).

    If ``as_of`` is today's ET date and the clock is before 16:15 ET, the
    session is not settled, so step back one weekday first.
    """
    clock = now or datetime.now(ET)
    if clock.tzinfo is None:
        clock = clock.replace(tzinfo=ET)
    else:
        clock = clock.astimezone(ET)
    today = clock.date()
    d = today if as_of is None else as_of
    if d == today and clock.time() < SESSION_READY_ET:
        d -= timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def download_eod_cbbo_day(
    ticker: str,
    day: date,
    *,
    api_key: Optional[str] = None,
) -> pd.DataFrame:
    client = _client(api_key)
    start, end = eod_window_bounds(day)
    data = client.timeseries.get_range(
        dataset=DATASET,
        schema="cbbo-1m",
        stype_in="parent",
        symbols=[parent_symbol(ticker)],
        start=start,
        end=end,
    )
    return data.to_df()


def _atm_row_for_day(
    ticker: str,
    day: date,
    spot: float,
    *,
    api_key: Optional[str] = None,
    rate_by_date: Optional[dict[date, float]] = None,
    dividend_yield: DividendYield = 0.0,
) -> Optional[AtmIvRow]:
    cbbo = download_eod_cbbo_day(ticker, day, api_key=api_key)
    opt_day = cbbo_df_to_option_day(cbbo)
    q = resolve_dividend_yield(ticker, day, dividend_yield)
    picked = pick_atm_iv_for_day(
        opt_day,
        spot,
        day,
        dividend_yield=q,
        rate_by_date=rate_by_date,
    )
    if picked is None:
        return None
    return stamp_atm_row(picked, ticker, source=SOURCE)


def _charge_day_cost(
    ticker: str,
    day: date,
    budget_remaining: list[float],
    *,
    api_key: Optional[str] = None,
) -> bool:
    """
    Reserve get_cost for one EOD window against budget_remaining.

    Returns False if the day cannot fit (and does not charge).
    """
    s, e = eod_window_bounds(day)
    day_cost = get_cost_usd(
        schema="cbbo-1m",
        symbols=[parent_symbol(ticker)],
        start=s,
        end=e,
        api_key=api_key,
    )
    if day_cost > budget_remaining[0]:
        print(
            f"[databento-iv] stop at {ticker} {day}: "
            f"day_cost=${day_cost:.4f} > remaining=${budget_remaining[0]:.4f}"
        )
        return False
    budget_remaining[0] -= day_cost
    return True


def bootstrap_symbol_eod(
    ticker: str,
    start: date,
    end: date,
    *,
    api_key: Optional[str] = None,
    budget_remaining: Optional[list[float]] = None,
    pause_every: int = 20,
    rate_by_date: Optional[dict[date, float]] = None,
    dividend_yield: DividendYield = 0.0,
) -> list[AtmIvRow]:
    """
    Download EOD CBBO windows day-by-day (oldest→newest) and reduce to ATM IV.

    budget_remaining: optional single-element list mutated as costs accrue
    (stop when exhausted). Weekdays with no spot (market holidays) are skipped
    before ``get_cost_usd``.
    """
    ticker = ticker.upper()
    spots = spot_from_yfinance(ticker, start, end)
    rows: list[AtmIvRow] = []
    days = trading_days(start, end)
    for i, day in enumerate(days, 1):
        if budget_remaining is not None and budget_remaining[0] <= 0:
            print(f"[databento-iv] budget exhausted before {ticker} {day}")
            break
        spot = spot_on_day(spots, day)
        if spot is None:
            continue
        try:
            if budget_remaining is not None and not _charge_day_cost(
                ticker, day, budget_remaining, api_key=api_key
            ):
                break
            row = _atm_row_for_day(
                ticker,
                day,
                spot,
                api_key=api_key,
                rate_by_date=rate_by_date,
                dividend_yield=dividend_yield,
            )
            if row is not None:
                rows.append(row)
        except Exception as exc:  # noqa: BLE001
            print(f"[databento-iv] {ticker} {day} failed: {exc}")
        if pause_every and i % pause_every == 0:
            print(f"[databento-iv] {ticker}: {i}/{len(days)} days, {len(rows)} IV rows")
    return rows


def gaps_csv_path(artifact: Path) -> Path:
    """Sidecar for (ticker, day, reason) rows that did not land in ``artifact``.

    ``atm_iv_databento_core3.csv`` → ``atm_iv_databento_core3.gaps.csv``.
    """
    return artifact.with_name(f"{artifact.stem}.gaps.csv")


def read_artifact(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def merge_artifact_frames(existing: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Combine IV rows, deduping on (as_of_date, ticker).

    Rows in ``new`` replace ``existing`` for the same key (newest source).
    """
    if existing is None or existing.empty:
        return new.copy() if new is not None else pd.DataFrame()
    if new is None or new.empty:
        return existing.copy()
    both = pd.concat([existing, new], ignore_index=True)
    as_of = pd.to_datetime(both["as_of_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    ticker = both["ticker"].astype(str).str.upper()
    both = both.assign(_as_of=as_of, _ticker=ticker)
    both = both.drop_duplicates(subset=["_as_of", "_ticker"], keep="last")
    return both.drop(columns=["_as_of", "_ticker"]).reset_index(drop=True)


def write_merged_artifact(
    df: pd.DataFrame,
    path: Path,
    *,
    overwrite: bool = False,
    existing: Optional[pd.DataFrame] = None,
) -> Path:
    """Write ``df`` to ``path``. Merge into the current file unless overwrite.

    ``existing`` is the snapshot taken before the first checkpoint. Passing it
    avoids re-reading a file this run already rewrote.
    """
    if not overwrite:
        base = existing if existing is not None else read_artifact(path)
        df = merge_artifact_frames(base, df)
    elif df is None or df.empty:
        # An empty run must not replace a prior artifact with a blank file.
        return path
    return write_artifact(df, path)


def bootstrap_eod_backwards(
    tickers: Iterable[str],
    start: date,
    end: date,
    *,
    api_key: Optional[str] = None,
    budget_remaining: Optional[list[float]] = None,
    pause_every: int = 20,
    checkpoint_path: Optional[Path] = None,
    overwrite: bool = False,
    sleep: Optional[Callable[[float], None]] = None,
    rate_by_date: Optional[dict[date, float]] = None,
    dividend_yield: DividendYield = 0.0,
) -> list[AtmIvRow]:
    """
    Fill EOD ATM IV newest→oldest, day-major across tickers.

    For each weekday from ``end`` back to ``start``, pull every ticker before
    moving to an older day. Stops when the next get_cost would exceed
    ``budget_remaining`` so recent history stays aligned across the set.

    Each get_cost is retried up to three times with exponential backoff. If it
    still fails, the run stops instead of skipping that day, and the last fully
    completed day is printed. A day is fully completed only when every ticker
    attempted that day produced a row. Failures are written to
    ``<artifact>.gaps.csv`` beside ``checkpoint_path``.

    When ``checkpoint_path`` already exists and ``overwrite`` is false, it is
    loaded once before the first checkpoint and merged. Duplicate
    (as_of_date, ticker) keys keep the row from this run.
    """
    tickers_t = [str(t).upper() for t in tickers]
    spots_by_ticker = {
        t: spot_from_yfinance(t, start, end) for t in tickers_t
    }
    rows: list[AtmIvRow] = []
    gaps: list[dict[str, str]] = []
    days = list(reversed(trading_days(start, end)))
    completed_days = 0
    oldest_kept: Optional[date] = None
    prior: Optional[pd.DataFrame] = None
    if checkpoint_path is not None and not overwrite and checkpoint_path.exists():
        prior = read_artifact(checkpoint_path)
    # Empty frame (not None) means "merge with nothing" so a later checkpoint
    # does not re-read a file this run already replaced.
    merge_base: Optional[pd.DataFrame] = None
    if not overwrite:
        merge_base = prior if prior is not None else pd.DataFrame()

    def _write_checkpoint() -> None:
        if checkpoint_path is None or not rows:
            return
        write_merged_artifact(
            rows_to_frame(rows),
            checkpoint_path,
            overwrite=overwrite,
            existing=merge_base,
        )

    def _write_gaps() -> None:
        if checkpoint_path is None or not gaps:
            return
        write_artifact(
            pd.DataFrame(gaps, columns=["ticker", "day", "reason"]),
            gaps_csv_path(checkpoint_path),
        )

    for i, day in enumerate(days, 1):
        if budget_remaining is not None and budget_remaining[0] <= 0:
            print(f"[databento-iv] budget exhausted before day {day}")
            break
        # Holidays have no spot. Skip them before get_cost (trading_days is weekdays only).
        day_tickers = tickers_with_spot(day, tickers_t, spots_by_ticker)
        if not day_tickers:
            continue
        if budget_remaining is not None:
            # Preflight full-day cost so we don't keep a partial oldest day.
            day_costs: dict[str, float] = {}
            try:
                for ticker in day_tickers:
                    s, e = eod_window_bounds(day)
                    day_costs[ticker] = get_cost_usd_retrying(
                        schema="cbbo-1m",
                        symbols=[parent_symbol(ticker)],
                        start=s,
                        end=e,
                        api_key=api_key,
                        sleep=sleep,
                    )
            except Exception as exc:  # noqa: BLE001
                # Do not continue into older days — that would skip a hole.
                print(
                    f"[databento-iv] get_cost failed for {day} "
                    f"after {COST_ATTEMPTS} attempts: {exc}"
                )
                last = oldest_kept.isoformat() if oldest_kept is not None else "none"
                print(f"[databento-iv] stopping; last fully completed day: {last}")
                break
            day_total = sum(day_costs.values())
            if day_total > budget_remaining[0]:
                print(
                    f"[databento-iv] stop before {day}: "
                    f"day_total=${day_total:.4f} > remaining=${budget_remaining[0]:.4f}"
                )
                break
            budget_remaining[0] -= day_total

        produced = 0
        for ticker in day_tickers:
            try:
                row = _atm_row_for_day(
                    ticker,
                    day,
                    spots_by_ticker[ticker][day],
                    api_key=api_key,
                    rate_by_date=rate_by_date,
                    dividend_yield=dividend_yield,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[databento-iv] {ticker} {day} failed: {exc}")
                gaps.append(
                    {"ticker": ticker, "day": day.isoformat(), "reason": str(exc)}
                )
                continue
            if row is None:
                print(f"[databento-iv] {ticker} {day} produced no row")
                gaps.append(
                    {
                        "ticker": ticker,
                        "day": day.isoformat(),
                        "reason": "no ATM IV row",
                    }
                )
                continue
            rows.append(row)
            produced += 1
        # A partial day is not completed, so the ETFs stay aligned in the log.
        if produced == len(day_tickers):
            completed_days += 1
            oldest_kept = day
        if pause_every and i % pause_every == 0:
            left = (
                f"${budget_remaining[0]:.2f}"
                if budget_remaining is not None
                else "n/a"
            )
            print(
                f"[databento-iv] backwards: {i}/{len(days)} weekdays scanned, "
                f"{completed_days} fully completed days, {len(gaps)} gaps, "
                f"{len(rows)} IV rows, oldest={oldest_kept}, budget left {left}"
            )
            _write_checkpoint()
            _write_gaps()
    _write_checkpoint()
    if gaps:
        _write_gaps()
        if checkpoint_path is not None:
            print(
                f"[databento-iv] wrote {len(gaps)} gaps → "
                f"{gaps_csv_path(checkpoint_path)}"
            )
    return rows


def run_cost_estimate(
    *,
    tickers: Iterable[str] = PHASE1_OPTIONABLE_ETFS,
    start: date = DEFAULT_START,
    end: date = DEFAULT_END,
    budget_usd: float = DEFAULT_BUDGET_USD,
    artifact: Optional[Path] = None,
) -> dict[str, Any]:
    report = estimate_cost_report(
        tickers, start=start, end=end, budget_usd=budget_usd
    )
    md = render_cost_markdown(report)
    out = artifact or Path("/opt/cursor/artifacts/databento_iv_cost_estimate.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    json_path = out.with_suffix(".json")
    import json

    json_path.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(md)
    print(f"\n[databento-iv] wrote {out}")
    print(f"[databento-iv] wrote {json_path}")
    return report


def run_bootstrap(
    tickers: Iterable[str] = PHASE1_OPTIONABLE_ETFS,
    *,
    start: date = DEFAULT_START,
    end: date = DEFAULT_END,
    budget_usd: float = DEFAULT_BUDGET_USD,
    artifact_path: Optional[Path] = None,
    upsert: bool = False,
    force: bool = False,
    backwards: bool = False,
    overwrite: bool = False,
) -> pd.DataFrame:
    tickers_t = [str(t).upper() for t in tickers]
    report = estimate_cost_report(tickers_t, start=start, end=end, budget_usd=budget_usd)
    eod_line = next(x for x in report["lines"] if x["mode"] == "eod_window")
    est = float(eod_line["cost_usd"] or 0.0)
    print(render_cost_markdown(report))
    if est > budget_usd and not force and not backwards:
        raise SystemExit(
            f"EOD estimate ${est:.2f} exceeds budget ${budget_usd:.2f}. "
            "Narrow --tickers/--start/--end, pass --backwards to fill newest→oldest "
            "until the budget, or pass --force after reviewing get_cost."
        )
    if backwards and est > budget_usd:
        print(
            f"[databento-iv] estimate ${est:.2f} > budget ${budget_usd:.2f}; "
            "backwards mode will stop when live get_cost exhausts the budget."
        )

    rate_by_date, dividend_for = load_iv_pricing_inputs(start, end)
    dividend_yield: DividendYield = dividend_for if dividend_for is not None else 0.0

    budget = [float(budget_usd)]
    out = artifact_path or Path("data/option_iv_history/atm_iv_databento.csv")
    if backwards:
        print(
            f"[databento-iv] backwards fill {','.join(tickers_t)} "
            f"{end} → {start} (budget ${budget_usd:.2f})"
        )
        all_rows = bootstrap_eod_backwards(
            tickers_t,
            start,
            end,
            budget_remaining=budget,
            checkpoint_path=out,
            overwrite=overwrite,
            rate_by_date=rate_by_date,
            dividend_yield=dividend_yield,
        )
    else:
        all_rows = []
        for ticker in tickers_t:
            print(
                f"[databento-iv] {ticker} {start} → {end} "
                f"(budget left ${budget[0]:.2f})"
            )
            rows = bootstrap_symbol_eod(
                ticker,
                start,
                end,
                budget_remaining=budget,
                rate_by_date=rate_by_date,
                dividend_yield=dividend_yield,
            )
            all_rows.extend(rows)
            write_merged_artifact(
                rows_to_frame(all_rows), out, overwrite=overwrite
            )
            print(f"[databento-iv] {ticker}: {len(rows)} days")
            if budget[0] <= 0:
                break

    df = rows_to_frame(all_rows)
    # Ensure source column is databento on rows from this run. A merge keeps
    # the source already stored on rows this run did not touch.
    if not df.empty:
        df["source"] = SOURCE
    write_merged_artifact(df, out, overwrite=overwrite)
    print(
        f"[databento-iv] wrote {len(df)} rows from this run → {out} "
        f"(budget left ${budget[0]:.2f})"
    )
    if upsert and not df.empty:
        try:
            n = upsert_supabase(df)
            print(f"[databento-iv] upserted {n} rows to Supabase option_iv_history")
        except Exception as exc:  # noqa: BLE001
            print(f"[databento-iv] Supabase upsert skipped/failed: {exc}")
    return df
