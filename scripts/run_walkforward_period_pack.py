#!/usr/bin/env python3
"""
Run the frozen research-card period pack and write period_matrix.json (+ markdown).

Equity sleeve: production Target_Weight walk-forward at RESEARCH_* assumptions.
Options book: phase1 sleeve when IV history is available; else status=uncovered
with cash-drag (0%) assumed inside the combined 50/50 book.

Example:
  PYTHONPATH=. python3 scripts/run_walkforward_period_pack.py \\
      --artifact-dir /opt/cursor/artifacts/walkforward_research_card \\
      --cost-bps 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from modules.holdout_ledger import (
    DEFAULT_LEDGER_PATH,
    maybe_append_from_pack,
)
from modules.research_card import (
    build_card_envelope,
    metrics_payload,
    options_pnl_to_period_returns,
    render_report_markdown,
    research_assumptions,
    write_json,
)
from modules.options_mtm import options_mtm_metrics_for_trades
from modules.research_allocator import (
    blend_period_returns_dynamic,
    book_mix_enabled,
    build_window_mix_series,
    load_research_vix_monthly,
    mix_summary_stats,
)
from modules.walkforward_metrics import blend_period_returns, exclude_error_windows
from run_walkforward_backtest import resolve_period, run_walkforward_backtest


def _try_options_trades(
    start: str,
    end: Optional[str],
    *,
    iv_csv: Optional[str],
    from_supabase: bool,
    options_book_usd: float,
    regime_gate: Optional[str] = None,
    allow_mixed_pricing: bool = False,
) -> tuple[str, Optional[pd.DataFrame], dict[str, Any], Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Return (status, trades_df|None, meta, prices|None, iv|None for MTM)."""
    try:
        from modules.options_sleeve import PHASE1_OPTIONABLE_ETFS
        from modules.options_sleeve_backtest import (
            load_iv_history,
            run_options_sleeve_backtest,
        )
        # Shared daily price helper lives on the options CLI module.
        from run_options_sleeve_backtest import fetch_daily_prices
    except Exception as e:  # noqa: BLE001
        return "error", None, {"error": str(e)}, None, None

    try:
        iv_paths = [Path(iv_csv)] if iv_csv else None
        iv = load_iv_history(
            iv_paths,
            from_supabase=from_supabase,
            allow_mixed_pricing=allow_mixed_pricing,
        )
    except FileNotFoundError as e:
        return "uncovered", None, {"reason": str(e)}, None, None
    except Exception as e:  # noqa: BLE001
        return "uncovered", None, {"reason": str(e)}, None, None

    iv_start, iv_end = iv["as_of_date"].min(), iv["as_of_date"].max()
    req_start = pd.Timestamp(start)
    req_end = pd.Timestamp(end) if end else iv_end
    use_start = max(req_start, iv_start)
    use_end = min(req_end, iv_end)
    if use_start > use_end:
        return (
            "uncovered",
            None,
            {
                "reason": "no_iv_overlap",
                "iv_start": str(iv_start.date()),
                "iv_end": str(iv_end.date()),
                "requested_start": str(req_start.date()),
                "requested_end": str(req_end.date()),
            },
            None,
            None,
        )

    tickers = list(PHASE1_OPTIONABLE_ETFS)
    dl_start = (use_start - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
    try:
        prices = fetch_daily_prices(tickers, dl_start, use_end.strftime("%Y-%m-%d"))
        sleeve = run_options_sleeve_backtest(
            iv,
            prices,
            start=str(use_start.date()),
            end=str(use_end.date()),
            mode="phase1",
            capital_usd=float(options_book_usd),
            regime_gate=regime_gate,  # type: ignore[arg-type]
        )
        trades = sleeve.trades
    except Exception as e:  # noqa: BLE001
        return "error", None, {"error": str(e)}, None, None

    meta = {
        "window_start": str(use_start.date()),
        "window_end": str(use_end.date()),
        "iv_rows": int(len(iv)),
        "n_trades": int(len(trades)),
        "clamped": bool(use_start != req_start or use_end != req_end),
        "skips_by_reason": dict(sleeve.skips_by_reason),
        "regime_gate": regime_gate
        or getattr(config, "OPTIONS_BACKTEST_REGIME_GATE", "strict"),
    }
    return "ok", trades, meta, prices, iv


def _combined_extra_fields(
    *,
    comb_status: str,
    comb_etf_w: float,
    comb_opt_w: float,
    has_usable_options: bool,
    mix_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    extra: dict[str, Any] = {
        "status": comb_status,
        "etf_weight": comb_etf_w,
        "options_weight": comb_opt_w,
        "note": (
            None
            if has_usable_options
            else "100% ETF sleeve — options IV uncovered for this period."
        ),
    }
    if mix_rows:
        extra.update(mix_summary_stats(mix_rows))
        extra["options_weight_target"] = [r["options_weight_target"] for r in mix_rows]
        extra["options_weight_realized"] = [r["options_weight_realized"] for r in mix_rows]
        extra["etf_weight_target"] = [r["etf_weight_target"] for r in mix_rows]
        extra["etf_weight_realized"] = [r["etf_weight_realized"] for r in mix_rows]
        extra["cash_weight_realized"] = [r["cash_weight_realized"] for r in mix_rows]
        extra["vix_lagged"] = [r.get("vix_lagged") for r in mix_rows]
        extra["vix_asof"] = [r.get("vix_asof") for r in mix_rows]
        extra["holding_start"] = [r.get("holding_start") for r in mix_rows]
    return extra


def _period_row_from_etf(
    period_id: str,
    results_df: pd.DataFrame,
    *,
    options_status: str,
    options_trades: Optional[pd.DataFrame],
    options_meta: dict[str, Any],
    assumptions: dict[str, Any],
    options_prices: Optional[pd.DataFrame] = None,
    options_iv: Optional[pd.DataFrame] = None,
    vix_monthly: Optional[pd.Series] = None,
) -> dict[str, Any]:
    spec = config.BACKTEST_PERIODS[period_id]
    horizon = results_df.attrs["horizon_label"]
    ppy = float(results_df.attrs["periods_per_year"])
    rf = float(results_df.attrs["risk_free_rate"])
    rf_source = str(results_df.attrs.get("risk_free_source", "flat_fallback"))
    opt_cap = float(assumptions["options_book_usd"])
    etf_w = float(assumptions["etf_weight"])
    opt_w = float(assumptions["options_weight"])
    peer = str(assumptions["headline_peer"])

    # Failed fits stay on steps.csv for audit, but they are not 0% returns.
    scored = exclude_error_windows(results_df)
    ret_col = f"Strategy_Return_{horizon}"
    etf_rets = scored[ret_col] if ret_col in scored.columns else pd.Series(dtype=float)
    period_rf: Optional[pd.Series] = None
    if "Period_RF" in scored.columns and len(scored) == len(etf_rets):
        period_rf = pd.Series(
            pd.to_numeric(scored["Period_RF"], errors="coerce").to_numpy(),
            index=etf_rets.index,
            dtype=float,
        )
    reb = scored["Rebalance_Date"].tolist() if "Rebalance_Date" in scored.columns else []
    if {"Holding_Start", "Holding_End"} <= set(scored.columns):
        windows = list(zip(scored["Holding_Start"], scored["Holding_End"]))
    else:
        windows = []

    n_trades = int(len(options_trades)) if options_trades is not None else 0
    # Usable options path: real IV overlap that produced a simulated sleeve
    # (or full-window coverage with zero trades because rules skipped). A
    # clamped window with zero trades is treated as no usable IV overlap.
    has_usable_options = (
        options_status == "ok"
        and options_trades is not None
        and (n_trades > 0 or not bool(options_meta.get("clamped", False)))
    )

    if has_usable_options:
        opt_rets = options_pnl_to_period_returns(
            options_trades,
            reb,
            windows,
            options_book_usd=opt_cap,
        )
        # Align to ETF positional index so 50/50 blend does not mis-join on labels.
        opt_rets = pd.Series(opt_rets.to_numpy(), index=etf_rets.index, dtype=float)
        opt_extra = {
            "status": "ok",
            "n_trades": n_trades,
            **{k: v for k, v in options_meta.items() if k != "n_trades"},
        }
        opt_summary = metrics_payload(
            opt_rets,
            initial_capital=opt_cap,
            risk_free_rate=rf,
            periods_per_year=ppy,
            period_rf=period_rf,
            risk_free_source=rf_source if period_rf is not None else None,
            extra=opt_extra,
        )
        if (
            options_prices is not None
            and options_iv is not None
            and not options_trades.empty
        ):
            window_start = str(options_meta.get("window_start", results_df.attrs.get("start_date")))
            window_end = str(options_meta.get("window_end", results_df.attrs.get("end_date")))
            if window_end in ("None", "latest", "") or window_end is None:
                window_end = str(options_meta.get("window_end", ""))
            if window_start and window_end:
                mtm = options_mtm_metrics_for_trades(
                    options_trades,
                    options_prices,
                    options_iv,
                    window_start=window_start,
                    window_end=window_end,
                    initial_capital=opt_cap,
                    fallback_annual_rf=rf,
                )
                opt_summary.update(mtm)
        comb_etf_w, comb_opt_w = etf_w, opt_w
        comb_status = "ok"
        mix_rows: list[dict[str, Any]] = []
        if book_mix_enabled() and windows:
            starts = [w[0] for w in windows]
            vix_series = vix_monthly if vix_monthly is not None else load_research_vix_monthly()
            mix_rows, _ = build_window_mix_series(starts, vix_series)
        comb_capital = float(assumptions["total_capital_usd"])
    else:
        # No usable IV overlap: report options as uncovered and put 100% of the
        # combined book in the ETF sleeve (do not invent IV or force cash drag).
        opt_rets = pd.Series(0.0, index=etf_rets.index, dtype=float)
        display_status = (
            options_status
            if options_status not in {"ok", "skipped"}
            else "uncovered"
        )
        opt_summary = metrics_payload(
            opt_rets,
            initial_capital=opt_cap,
            risk_free_rate=rf,
            periods_per_year=ppy,
            period_rf=period_rf,
            risk_free_source=rf_source if period_rf is not None else None,
            extra={
                "status": display_status,
                "n_trades": n_trades,
                **options_meta,
                "note": (
                    "No usable IV overlap for this window — options PnL not simulated. "
                    "Combined book assumes 100% ETF sleeve (no cash drag)."
                ),
            },
        )
        comb_etf_w, comb_opt_w = 1.0, 0.0
        comb_status = "etf_only_no_iv"

    if has_usable_options and mix_rows and len(mix_rows) == len(etf_rets):
        rf_stub = period_rf if period_rf is not None else (rf / ppy if ppy > 0 else rf)
        combined_rets = blend_period_returns_dynamic(
            etf_rets, opt_rets, mix_rows, rf_per_period=rf_stub
        )
        comb_etf_w = float(mix_rows[-1]["etf_weight_realized"])
        comb_opt_w = float(mix_rows[-1]["options_weight_realized"])
    else:
        combined_rets = blend_period_returns(
            etf_rets, opt_rets, left_weight=comb_etf_w, right_weight=comb_opt_w
        )
    peer_col = f"{peer}_Return_{horizon}"
    peer_rets = (
        pd.Series(scored[peer_col].to_numpy(), index=etf_rets.index, dtype=float)
        if peer_col in scored.columns and len(scored) == len(etf_rets)
        else None
    )
    # Always mark combined wealth on the full $100k book (100% ETF when no IV).
    combined_summary = metrics_payload(
        combined_rets,
        initial_capital=float(assumptions["total_capital_usd"]),
        risk_free_rate=rf,
        periods_per_year=ppy,
        benchmark_returns=peer_rets,
        period_rf=period_rf,
        risk_free_source=rf_source if period_rf is not None else None,
        extra=_combined_extra_fields(
            comb_status=comb_status,
            comb_etf_w=comb_etf_w,
            comb_opt_w=comb_opt_w,
            has_usable_options=has_usable_options,
            mix_rows=mix_rows,
        ),
    )

    etf_summary = dict(results_df.attrs["strategy_summary"])
    from modules.backtest_tax import after_tax_block

    # Nullable ETF-leg after_tax schema (v1). Pack default tax_model=off → pre-tax.
    # Full lot-level TLH sim is not run here; --with-tlh only flips the scaffold on.
    etf_summary["after_tax"] = after_tax_block(
        tax_model=str(assumptions.get("tax_model")),
        tax_scenario=str(assumptions.get("tax_scenario")),
        with_tlh=bool(assumptions.get("with_tlh")),
    )
    benches = dict(results_df.attrs["benchmark_summaries"])

    return {
        "period_id": period_id,
        "label": spec.get("label"),
        "start": results_df.attrs.get("start_date"),
        "end": results_df.attrs.get("end_date"),
        "tune": bool(spec.get("tune", True)),
        "coverage": results_df.attrs.get("coverage"),
        "n_error_windows": int(
            (etf_summary or {}).get("n_error_windows")
            or results_df.attrs.get("n_error_windows")
            or 0
        ),
        "survivorship_complete": bool(results_df.attrs.get("survivorship_complete", False)),
        "etf": etf_summary,
        "options": opt_summary,
        "combined": combined_summary,
        "benchmarks": benches,
    }


def run_period_pack(
    periods: list[str],
    *,
    artifact_dir: Path,
    cost_bps: float,
    smoke: bool,
    iv_csv: Optional[str],
    from_supabase: bool,
    skip_options: bool,
    regime_gate: Optional[str] = None,
    exit_rule: Optional[str] = None,
    with_tlh: bool = False,
    tax_scenario: Optional[str] = None,
    allow_mixed_pricing: bool = False,
    holdout_note: str = "",
    holdout_prs: Optional[str] = None,
    holdout_ledger_path: Optional[Path] = None,
) -> dict[str, Any]:
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    assumptions = research_assumptions(
        cost_bps_one_way=cost_bps,
        regime_gate=regime_gate,
        exit_rule=exit_rule,
        with_tlh=with_tlh,
        tax_scenario=tax_scenario,
    )
    period_rows: list[dict[str, Any]] = []
    vix_monthly = load_research_vix_monthly() if book_mix_enabled() else None

    universe = None
    if smoke:
        universe = [
            "SPY",
            "QQQ",
            "IWM",
            "XLK",
            "XLF",
            "XLE",
            "XLV",
            "VTI",
            "VGT",
            "VOO",
            "JEPI",
        ]

    for period_id in periods:
        key = period_id.upper()
        pid, start, end, step, tune = resolve_period(key, None, None, None)
        if not tune:
            print(f"NOTE: {pid} is HOLD_OUT / tune=False — reporting only.")
        print(f"\n>>> Pack period {pid} ({start} → {end or 'latest'}) step={step}M")

        results = run_walkforward_backtest(
            start_date=start,
            end_date=end,
            initial_capital=float(assumptions["etf_capital_usd"]),
            rebalance_step_months=step,
            cost_bps_one_way=cost_bps,
            period_id=pid,
            universe=universe,
            artifact_dir=artifact_dir / "etf",
            exit_rule=str(assumptions.get("exit_rule") or exit_rule),
        )
        if results.empty:
            period_rows.append(
                {
                    "period_id": pid,
                    "label": config.BACKTEST_PERIODS[pid].get("label"),
                    "start": start,
                    "end": end,
                    "error": "empty_walkforward",
                }
            )
            continue

        if skip_options:
            opt_status, trades, opt_meta, opt_prices, opt_iv = (
                "skipped",
                None,
                {"reason": "skip_options"},
                None,
                None,
            )
        else:
            opt_status, trades, opt_meta, opt_prices, opt_iv = _try_options_trades(
                start,
                end,
                iv_csv=iv_csv,
                from_supabase=from_supabase,
                options_book_usd=float(assumptions["options_book_usd"]),
                regime_gate=regime_gate or assumptions.get("regime_gate"),
                allow_mixed_pricing=allow_mixed_pricing,
            )

        row = _period_row_from_etf(
            pid,
            results,
            options_status=opt_status,
            options_trades=trades,
            options_meta=opt_meta,
            assumptions=assumptions,
            options_prices=opt_prices,
            options_iv=opt_iv,
            vix_monthly=vix_monthly,
        )
        period_rows.append(row)
        write_json(artifact_dir / "etf" / pid / "period_row.json", row)

    card = build_card_envelope(period_rows, assumptions=assumptions)
    write_json(artifact_dir / "period_matrix.json", card)
    md = render_report_markdown(card)
    (artifact_dir / "WALKFORWARD_REPORT.md").write_text(md)
    print(f"\nWrote {artifact_dir / 'period_matrix.json'}")
    print(f"Wrote {artifact_dir / 'WALKFORWARD_REPORT.md'}")
    ledger_result = maybe_append_from_pack(
        card,
        periods,
        ledger_path=holdout_ledger_path or DEFAULT_LEDGER_PATH,
        pr_numbers=holdout_prs,
        note=holdout_note,
    )
    if ledger_result is not None:
        print(
            f"HOLD_OUT usage log: appended run_id={card.get('run_id')} "
            f"(running HOLD_OUT views={ledger_result['holdout_view_count']})"
        )
        print(f"Wrote {holdout_ledger_path or DEFAULT_LEDGER_PATH}")
    return card


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--periods",
        default=",".join(config.RESEARCH_CARD_PERIODS),
        help="Comma-separated BACKTEST_PERIODS ids",
    )
    parser.add_argument(
        "--artifact-dir",
        default="/opt/cursor/artifacts/walkforward_research_card",
    )
    parser.add_argument(
        "--cost-bps",
        type=float,
        default=float(config.RESEARCH_EQUITY_COST_BPS_ONE_WAY),
    )
    parser.add_argument("--smoke", action="store_true", help="Tiny liquid universe")
    parser.add_argument("--iv-csv", default=None)
    parser.add_argument("--from-supabase", action="store_true")
    parser.add_argument(
        "--allow-mixed-pricing",
        action="store_true",
        help=(
            "Pass through to load_iv_history: allow a ticker to mix iv_pricing "
            "labels across dates (same flag as run_options_sleeve_backtest). "
            "Needed for current Supabase history where Core3 has r0q0 bulk + "
            "a short dtb3_ttm tip."
        ),
    )
    parser.add_argument(
        "--skip-options",
        action="store_true",
        help="ETF-only pack; options leg treated as idle cash in combined book",
    )
    parser.add_argument(
        "--regime-gate",
        default=None,
        choices=("off", "production", "strict"),
        help="IVR entry gate for options sleeve (default: config OPTIONS_BACKTEST_REGIME_GATE)",
    )
    parser.add_argument(
        "--exit-rule",
        default=None,
        choices=("calendar_3m", "signal_with_confirmation", "signal_forecast_only"),
        help=(
            "ETF holding exit rule (default: config.RESEARCH_EXIT_RULE). "
            "Hero confirmation vs forecast-only ablation vs legacy calendar_3m."
        ),
    )
    parser.add_argument(
        "--with-tlh",
        action="store_true",
        default=False,
        help=(
            "Enable research tax_model=on for ETF-leg after-tax schema "
            "(federal-only rates by default). Off by default; HOLD_OUT stays pre-tax reporting. "
            "Does not regenerate headline after-tax numbers until the lot sim lands."
        ),
    )
    parser.add_argument(
        "--tax-scenario",
        default=None,
        choices=("federal_only", "federal_plus_state"),
        help=(
            "Tax rate scenario for assumptions.tax_rates "
            "(default: config.RESEARCH_TAX_SCENARIO = federal_only). "
            "federal_plus_state is an optional sensitivity label, not the hero default."
        ),
    )
    parser.add_argument(
        "--note",
        default="",
        help="Optional note stored on the HOLD_OUT usage ledger row when HOLD_OUT is in the pack.",
    )
    parser.add_argument(
        "--prs",
        default="",
        help=(
            "Comma-separated PR numbers associated with this HOLD_OUT view "
            "(written to the hold-out usage ledger)."
        ),
    )
    parser.add_argument(
        "--holdout-ledger",
        default=None,
        help=(
            "Override path for data/research_card/holdout_ledger.csv "
            "(tests / local overrides)."
        ),
    )
    args = parser.parse_args()
    periods = [p.strip().upper() for p in args.periods.split(",") if p.strip()]
    run_period_pack(
        periods,
        artifact_dir=Path(args.artifact_dir),
        cost_bps=float(args.cost_bps),
        smoke=bool(args.smoke),
        iv_csv=args.iv_csv,
        from_supabase=bool(args.from_supabase),
        skip_options=bool(args.skip_options),
        regime_gate=args.regime_gate,
        exit_rule=args.exit_rule,
        with_tlh=bool(args.with_tlh),
        tax_scenario=args.tax_scenario,
        allow_mixed_pricing=bool(args.allow_mixed_pricing),
        holdout_note=str(args.note or ""),
        holdout_prs=str(args.prs or "") or None,
        holdout_ledger_path=Path(args.holdout_ledger) if args.holdout_ledger else None,
    )


if __name__ == "__main__":
    main()
