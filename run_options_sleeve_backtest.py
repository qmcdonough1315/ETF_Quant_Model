#!/usr/bin/env python3
"""
Point-in-time options sleeve backtest (checklist #10).

Uses stored ATM IV → IVR only (no demo IV). Periods from config.BACKTEST_PERIODS /
BACKTEST_PERIODS.md. When IV history does not cover a named stress window, the
run reports the overlap and refuses to invent data.

Examples:
  PYTHONPATH=. python3 run_options_sleeve_backtest.py --from-supabase
  PYTHONPATH=. python3 run_options_sleeve_backtest.py --iv-csv data/option_iv_history/atm_iv_from_supabase.csv
  PYTHONPATH=. python3 run_options_sleeve_backtest.py --period HOLD_OUT --from-supabase
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import date
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import yfinance as yf

import config
from modules.options_sleeve import PHASE1_OPTIONABLE_ETFS
from modules.options_sleeve_backtest import (
    SleeveBacktestResult,
    load_iv_history,
    log_iv_rows_per_ticker,
    run_options_sleeve_backtest,
    summarize_sleeve_runs,
)


LIMITATIONS = """
LIMITATIONS (read before trusting numbers)
- No historical option chains: strikes are OTM% proxies; marks are Black–Scholes
  with stored ATM IV (flat smile). Not fantasy fills of live mids, but also not
  exchange prints.
- Entry/exit package credit: sell@bid / buy@ask when IV rows carry quotes; else
  BS mid × OPTIONS_FILL_CREDIT_FRACTION. Round-trip fees: OPTIONS_CONTRACT_FEE_USD
  per contract per leg (open + close; assignment ignored).
- Per-trade size uses the production per-name margin cap (~2% of book), not the
  full $25k sleeve on every ticker. Concurrent multi-name risk is not netted to a
  hard sleeve ceiling — treat aggregate P&L as an upper-bound research view.
- Factor axis uses trailing ~3M return z-scores as a stand-in for weekly
  Total_Expected_Return_3M composites — same ±0.5 gates, different signal source.
- IV history quality bounds the sample. Multi-year COVID/BEAR_22 need deeper
  option_iv_history (Wave E / #8). We never synthesize IVR.
- Ignores early exercise, pin, ex-div, borrow, and assignment (see future #11).
"""


def default_options_sleeve_artifact(period_id: str, *, as_of: Optional[date] = None) -> Path:
    day = (as_of or date.today()).isoformat()
    return Path(f"artifacts/options_sleeve/{period_id}_{day}.md")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_head() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def _collect_options_knobs() -> dict[str, Any]:
    knobs: dict[str, Any] = {}
    for name in dir(config):
        if name.startswith("OPTIONS_"):
            knobs[name] = getattr(config, name)
    return dict(sorted(knobs.items()))


def _iv_input_files(
    paths: list[Path] | None,
    *,
    from_supabase: bool,
    iv_row_count: int,
) -> list[dict[str, Any]]:
    if from_supabase:
        return [
            {
                "path": "supabase:option_iv_history",
                "sha256": None,
                "row_count": iv_row_count,
            }
        ]
    entries: list[dict[str, Any]] = []
    if not paths:
        return entries
    for path in paths:
        if path.name.endswith(".gaps.csv"):
            continue
        raw = pd.read_csv(path)
        entries.append(
            {
                "path": str(path),
                "sha256": _sha256_file(path),
                "row_count": int(len(raw)),
            }
        )
    return entries


def _iv_by_ticker(history: pd.DataFrame) -> dict[str, dict[str, Any]]:
    by_ticker: dict[str, dict[str, Any]] = {}
    for ticker in sorted(history["ticker"].astype(str).str.upper().unique()):
        sub = history.loc[history["ticker"].astype(str).str.upper() == ticker]
        dates = sub["as_of_date"]
        by_ticker[ticker] = {
            "row_count": int(len(sub)),
            "first_date": dates.min().date().isoformat() if len(sub) else None,
            "last_date": dates.max().date().isoformat() if len(sub) else None,
        }
    return by_ticker


def _iv_pricing_by_ticker(history: pd.DataFrame) -> dict[str, Any]:
    if "iv_pricing" not in history.columns:
        return {}
    out: dict[str, Any] = {}
    for ticker in sorted(history["ticker"].astype(str).str.upper().unique()):
        sub = history.loc[history["ticker"].astype(str).str.upper() == ticker, "iv_pricing"]
        vals = sorted({str(v) for v in sub.dropna().unique()})
        if not vals:
            continue
        out[ticker] = vals[0] if len(vals) == 1 else vals
    return out


def _skip_payload(label: str, result: SleeveBacktestResult) -> dict[str, Any]:
    return {
        "mode": label,
        "by_reason": dict(result.skips_by_reason),
        "by_ticker": result.skips_by_ticker,
    }


def build_options_sleeve_summary(
    *,
    period_id: str,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    iv: pd.DataFrame,
    iv_paths: list[Path] | None,
    from_supabase: bool,
    source_priority: tuple[str, ...],
    capital_usd: float,
    phase1_run: SleeveBacktestResult,
    naive_run: SleeveBacktestResult,
    regime_gate: str,
) -> dict[str, Any]:
    return {
        "period_id": period_id,
        "window_start": window_start.date().isoformat(),
        "window_end": window_end.date().isoformat(),
        "iv_history_rows": int(len(iv)),
        "iv_history_span": {
            "start": iv["as_of_date"].min().date().isoformat(),
            "end": iv["as_of_date"].max().date().isoformat(),
        },
        "input_files": _iv_input_files(iv_paths, from_supabase=from_supabase, iv_row_count=len(iv)),
        "iv_by_ticker": _iv_by_ticker(iv),
        "source_priority": list(source_priority),
        "iv_pricing_by_ticker": _iv_pricing_by_ticker(iv),
        "options_knobs": _collect_options_knobs(),
        "regime_gate": regime_gate,
        "sleeve_capital_usd": capital_usd,
        "git_commit": _git_head(),
        "skips": [
            _skip_payload("phase1_rules", phase1_run),
            _skip_payload("naive_short_put", naive_run),
        ],
    }


def resolve_period(period_id: Optional[str]) -> tuple[str, Optional[str], Optional[str]]:
    if not period_id:
        return "IV_OVERLAP", None, None
    key = period_id.upper()
    if key not in config.BACKTEST_PERIODS:
        known = ", ".join(sorted(config.BACKTEST_PERIODS))
        raise SystemExit(f"Unknown --period {period_id!r}. Choose from: {known}")
    spec = config.BACKTEST_PERIODS[key]
    return key, spec.get("start"), spec.get("end")


def fetch_daily_prices(tickers: list[str], start: str, end: Optional[str]) -> pd.DataFrame:
    end_download = None
    if end:
        # yfinance end is exclusive-ish; pad a few days
        end_download = (pd.Timestamp(end) + pd.Timedelta(days=5)).strftime("%Y-%m-%d")
    # Option-strike / BS mark path: OTM% proxies and Black–Scholes marks need
    # actual traded (unadjusted) closes, not total-return Adj Close. SPY in the
    # summary benchmark therefore reflects price return, not total return.
    raw = yf.download(
        tickers,
        start=start,
        end=end_download,
        interval="1d",
        auto_adjust=False,
        progress=False,
        threads=True,
    )
    if isinstance(raw.columns, pd.MultiIndex):
        px = raw["Close"].copy()
    else:
        px = raw[["Close"]].copy() if "Close" in raw.columns else raw.copy()
        if len(tickers) == 1:
            px.columns = [tickers[0]]
    px.index = pd.to_datetime(px.index).tz_localize(None).normalize()
    px = px.sort_index()
    px.columns = [str(c).upper() for c in px.columns]
    return px


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--period", default=None, help="BACKTEST_PERIODS id (optional)")
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument(
        "--iv-csv",
        action="append",
        default=None,
        dest="iv_csvs",
        metavar="PATH",
        help="Path to option_iv_history CSV (repeatable)",
    )
    parser.add_argument(
        "--from-supabase",
        action="store_true",
        help="Read option_iv_history from Supabase only (no local CSV)",
    )
    parser.add_argument(
        "--source-priority",
        default="databento_cbbo,thetadata_eod",
        help="Comma-separated source preference for duplicate (ticker, date) rows",
    )
    parser.add_argument(
        "--allow-mixed-pricing",
        action="store_true",
        help="Allow one ticker to mix iv_pricing values in loaded history",
    )
    parser.add_argument(
        "--artifact",
        default=None,
        help=(
            "Markdown metrics path (default: "
            "artifacts/options_sleeve/<period>_<YYYY-MM-DD>.md)"
        ),
    )
    parser.add_argument("--capital", type=float, default=None)
    parser.add_argument(
        "--regime-gate",
        default=None,
        choices=("off", "production", "strict"),
        help="IVR entry gate: off (ablation), production (OPTIONS_IVR_MIN), strict (research sticker)",
    )
    args = parser.parse_args()

    period_id, p_start, p_end = resolve_period(args.period)
    start = args.start or p_start
    end = args.end if args.end is not None else p_end

    print("=" * 72)
    print(f"OPTIONS SLEEVE BACKTEST [{period_id}]")
    print("=" * 72)
    print(LIMITATIONS)

    paths = [Path(p) for p in args.iv_csvs] if args.iv_csvs else None
    source_priority = tuple(s.strip() for s in args.source_priority.split(",") if s.strip())
    iv = load_iv_history(
        paths,
        from_supabase=args.from_supabase,
        source_priority=source_priority,
        allow_mixed_pricing=args.allow_mixed_pricing,
    )
    log_iv_rows_per_ticker(iv)
    iv_start, iv_end = iv["as_of_date"].min(), iv["as_of_date"].max()
    print(f"IV history total: {len(iv)} rows | {iv_start.date()} → {iv_end.date()}")
    print(f"Tickers: {sorted(iv['ticker'].unique())}")

    # Clamp requested window to IV availability (never invent).
    req_start = pd.Timestamp(start) if start else iv_start
    req_end = pd.Timestamp(end) if end else iv_end
    use_start = max(req_start, iv_start)
    use_end = min(req_end, iv_end)
    if use_start > use_end:
        raise SystemExit(
            f"No overlap between requested [{req_start.date()} → {req_end.date()}] "
            f"and IV history [{iv_start.date()} → {iv_end.date()}]. "
            "Backfill option_iv_history (#8) before running this stress window."
        )
    if use_start != req_start or use_end != req_end:
        print(
            f"NOTE: clamped period to IV overlap {use_start.date()} → {use_end.date()} "
            f"(requested {req_start.date()} → {req_end.date()})"
        )

    capital = float(
        args.capital
        if args.capital is not None
        else getattr(config, "OPTIONS_PAPER_CAPITAL_USD", 25_000.0)
    )
    tickers = list(PHASE1_OPTIONABLE_ETFS)
    # Pull a bit of prehistory for trailing composites / IVR warm-up.
    dl_start = (use_start - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
    prices = fetch_daily_prices(tickers, dl_start, use_end.strftime("%Y-%m-%d"))
    print(f"Daily prices: {prices.shape[0]} sessions × {prices.shape[1]} names")

    gate = args.regime_gate or getattr(config, "OPTIONS_BACKTEST_REGIME_GATE", "strict")
    phase1_run = run_options_sleeve_backtest(
        iv,
        prices,
        start=str(use_start.date()),
        end=str(use_end.date()),
        mode="phase1",
        capital_usd=capital,
        regime_gate=gate,
    )
    always_skip_run = run_options_sleeve_backtest(
        iv,
        prices,
        start=str(use_start.date()),
        end=str(use_end.date()),
        mode="always_skip",
        capital_usd=capital,
        regime_gate=gate,
    )
    naive_run = run_options_sleeve_backtest(
        iv,
        prices,
        start=str(use_start.date()),
        end=str(use_end.date()),
        mode="naive_short_put",
        capital_usd=capital,
        regime_gate=gate,
    )
    runs = {
        "phase1_rules": phase1_run.trades,
        "always_skip": always_skip_run.trades,
        "naive_short_put": naive_run.trades,
    }

    spy = prices["SPY"] if "SPY" in prices.columns else None
    summary = summarize_sleeve_runs(
        runs,
        capital_usd=capital,
        spy_prices=spy,
        start=use_start,
        end=use_end,
    )

    print("\n" + "=" * 72)
    print("BENCHMARK SUMMARY")
    print("=" * 72)
    show = summary.copy()
    show["total_pnl_usd"] = show["total_pnl_usd"].map(lambda v: f"${v:,.2f}")
    show["return_on_sleeve_capital"] = show["return_on_sleeve_capital"].map(
        lambda v: f"{v*100:+.2f}%"
    )
    show["win_rate"] = show["win_rate"].map(
        lambda v: "n/a" if pd.isna(v) else f"{v*100:.1f}%"
    )
    show["avg_pnl_per_trade"] = show["avg_pnl_per_trade"].map(
        lambda v: "n/a" if pd.isna(v) else f"${v:,.2f}"
    )
    print(show.to_string(index=False))

    def _print_skip_summary(label: str, skip_map: dict[str, int], by_ticker: dict) -> None:
        if not skip_map:
            return
        print(f"\nSkip summary ({label}):")
        for reason, count in sorted(skip_map.items()):
            print(f"  {reason}: {count}")
        if by_ticker:
            print("  by ticker:")
            for ticker, reasons in sorted(by_ticker.items()):
                parts = ", ".join(f"{k}={v}" for k, v in sorted(reasons.items()))
                print(f"    {ticker}: {parts}")

    _print_skip_summary(
        "phase1_rules",
        phase1_run.skips_by_reason,
        phase1_run.skips_by_ticker,
    )
    _print_skip_summary(
        "naive_short_put",
        naive_run.skips_by_reason,
        naive_run.skips_by_ticker,
    )

    phase = runs["phase1_rules"]
    if not phase.empty:
        print("\nExit reason counts (phase1):")
        print(phase["exit_reason"].value_counts().to_string())
        print("\nSample trades:")
        print(
            phase.head(8)[
                [
                    "entry_date",
                    "ticker",
                    "structure",
                    "iv_rank",
                    "pnl_usd",
                    "exit_reason",
                ]
            ].to_string(index=False)
        )

    artifact = (
        Path(args.artifact)
        if args.artifact
        else default_options_sleeve_artifact(period_id)
    )
    artifact.parent.mkdir(parents=True, exist_ok=True)

    def _md_table(df: pd.DataFrame) -> str:
        cols = list(df.columns)
        header = "| " + " | ".join(str(c) for c in cols) + " |"
        sep = "| " + " | ".join("---" for _ in cols) + " |"
        body = [
            "| " + " | ".join(str(row[c]) for c in cols) + " |"
            for _, row in df.iterrows()
        ]
        return "\n".join([header, sep, *body])

    lines = [
        f"# Options sleeve backtest — {period_id}",
        "",
        f"- Window used: `{use_start.date()}` → `{use_end.date()}`",
        f"- IV rows: {len(iv)} ({iv_start.date()} → {iv_end.date()})",
        f"- Sleeve capital (benchmark denominator): ${capital:,.0f}",
        f"- Per-trade sizing budget: name margin cap (see `max_name_margin_usd`)",
        "",
        "## Benchmarks",
        "",
        _md_table(summary),
        "",
        "## Limitations",
        LIMITATIONS,
    ]
    if not phase.empty:
        exit_df = phase["exit_reason"].value_counts().rename_axis("exit_reason").reset_index(name="count")
        lines.extend(["", "## Phase 1 exit reasons", "", _md_table(exit_df)])
    artifact.write_text("\n".join(lines))
    summary_path = artifact.parent / "summary.json"
    summary_payload = build_options_sleeve_summary(
        period_id=period_id,
        window_start=use_start,
        window_end=use_end,
        iv=iv,
        iv_paths=paths,
        from_supabase=args.from_supabase,
        source_priority=source_priority,
        capital_usd=capital,
        phase1_run=phase1_run,
        naive_run=naive_run,
        regime_gate=gate,
    )
    summary_path.write_text(json.dumps(summary_payload, indent=2, sort_keys=True))
    print(f"\nWrote artifact: {artifact}")
    print(f"Wrote summary: {summary_path}")


if __name__ == "__main__":
    main()
