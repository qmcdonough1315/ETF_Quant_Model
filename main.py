import json
import sys
from datetime import datetime
from pathlib import Path

import config
from modules.data_ingestion import fetch_all_data
from modules.dynamic_beta_estimator import run_kalman_filter_regressions
from modules.factor_forecaster import generate_factor_forecasts
from modules.point_in_time import (
    data_staleness_records,
    ken_french_asof,
    live_decision_asof,
    warn_stale_factors,
)
from modules.fund_scorer import score_and_rank_funds
from modules.portfolio_optimizer import portfolio_expected_metrics
from modules.options_composite import composites_from_scores_df
from modules.realism_diagnostics import (
    format_realism_report,
    realism_metric_records,
    run_realism_diagnostics,
)
from modules.log_redaction import redact_secrets
from modules.supabase_exporter import export_to_supabase

try:
    from modules.paper_portfolio import run_paper_portfolio_step
except Exception:  # pragma: no cover - optional until module is synced
    run_paper_portfolio_step = None


def _load_wash_restricted_tickers() -> list[str]:
    """Active wash-sale bans from persisted ledger (empty if DB missing)."""
    try:
        from modules.paper_ledger_store import (
            active_wash_restricted_tickers,
            load_ledger_from_supabase,
        )

        ledger, _run_count = load_ledger_from_supabase()
        return active_wash_restricted_tickers(ledger.wash)
    except Exception as exc:  # noqa: BLE001
        print(f"  • wash-sale load skipped: {exc}")
        return []


def _refuse_stale_data(records: list[dict], decision_asof) -> None:
    """Exit before any artifact, Supabase, or paper write."""
    print(
        f"  • Refusing to publish: inputs are stale as of {decision_asof} "
        "(FAIL_ON_STALE_DATA=True). No artifact, Supabase, or paper write."
    )
    for row in records:
        print(
            f"    - data_staleness {row['ticker_or_factor']} "
            f"age_months={row['value']}"
        )
    sys.exit(1)


def main():
    print(f"Initializing Quantitative Pipeline ({config.FORECAST_HORIZON_MONTHS}-Month Horizon)...")

    # 1. Ingest Data
    prices, factors, macro = fetch_all_data(config.ETF_POPULATION)

    # Point-in-time Ken French: month-T factors are published in T+1.
    # Date the decision as this calendar month so the 1-month lag keeps
    # everything published through the previous month.
    today = datetime.now().strftime("%Y-%m-%d")
    decision_asof = live_decision_asof()
    factors_pit = ken_french_asof(factors, decision_asof)
    through = factors_pit.index.max() if len(factors_pit.index) else "none"
    print(
        f"  • Ken French PIT lag={config.KEN_FRENCH_PUBLICATION_LAG_MONTHS}m "
        f"(asof {decision_asof} → factors through {through})"
    )
    warn_stale_factors(factors, decision_asof, today)
    stale_records = data_staleness_records(factors, macro, decision_asof, today)
    if stale_records and config.FAIL_ON_STALE_DATA:
        _refuse_stale_data(stale_records, decision_asof)
    if stale_records:
        print(
            "  • FAIL_ON_STALE_DATA is off; continuing. "
            "Supabase export will include data_staleness."
        )
        for row in stale_records:
            print(
                f"    - data_staleness {row['ticker_or_factor']} "
                f"age_months={row['value']}"
            )

    # 2. Kalman Filter Betas
    beta_profiles = run_kalman_filter_regressions(prices, factors_pit)

    # 3. Forecast Factor Returns
    forecast_report = generate_factor_forecasts(factors_pit, macro)

    print(f"--- PREDICTED {config.FORECAST_HORIZON_MONTHS}-MONTH FACTOR EXCESS RETURNS ---")
    for factor, ret in forecast_report["predictions"].items():
        print(f"  • {factor:8s}: {ret * 100:+.2f}%")

    # --- TAX-LOSS HARVESTING / WASH-SALE RESTRICTIONS ---
    recent_wash_sales = _load_wash_restricted_tickers()
    if recent_wash_sales:
        print(f"  • Wash-sale restricted: {', '.join(recent_wash_sales)}")

    # 4. Score funds and size via long-only max-Sharpe MVO
    #    (single-name + category caps; holdings count is endogenous)
    top_picks, top_betas, scores_df = score_and_rank_funds(
        beta_profiles=beta_profiles,
        forecast_report=forecast_report,
        prices=prices,
        restricted_tickers=recent_wash_sales,
    )
    options_composites = composites_from_scores_df(scores_df)

    n_holdings = len(top_picks)
    print(
        f"\n--- ETF PORTFOLIO ({n_holdings} holdings, "
        f"{config.FORECAST_HORIZON_MONTHS}-MONTH EXPECTED RETURNS & WEIGHTS) ---"
    )
    cols = ["Ticker", "Total_Expected_Return_3M", "Volatility", "Target_Weight"]
    if "Category" in top_picks.columns:
        cols = ["Ticker", "Category", "Total_Expected_Return_3M", "Volatility", "Target_Weight"]
    print(top_picks[cols].to_string(index=False))

    print(f"\n--- FACTOR BETAS PROJECTION TABLE ({n_holdings} ETFs) ---")
    print(top_betas.to_string(index=False))

    port_exp_return, port_vol, port_sharpe = portfolio_expected_metrics(top_picks, prices)

    print("\n--- PORTFOLIO SUMMARY METRICS ---")
    print(f"  • Total Expected Return (3M) : {port_exp_return:+.2%}")
    print(f"  • Expected Volatility (3M)   : {port_vol:.2%}")
    print(
        f"  • Expected Sharpe (3M E[r]/σ) : {port_sharpe:.2f} "
        "(not annualized — see realism diagnostics)"
    )

    realism = run_realism_diagnostics(
        predictions=forecast_report["predictions"],
        factors=factors_pit,
        holdings=top_picks,
        scores_df=scores_df,
        beta_profiles=beta_profiles,
        prices=prices,
        port_return=port_exp_return,
        port_vol=port_vol,
        port_sharpe=port_sharpe,
    )
    print()
    print(format_realism_report(realism))
    print()

    artifact_dir = Path("data/realism")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = artifact_dir / f"realism_{today}.json"
    artifact_path.write_text(json.dumps(realism, indent=2, default=str))
    print(f"  • Realism artifact → {artifact_path}")

    extra_records = realism_metric_records(realism, today)
    if stale_records:
        extra_records = [*extra_records, *stale_records]
    # A paper-portfolio failure must not block this export. Both failures are
    # remembered and turn the process red only after the export has been attempted.
    export_error = None
    try:
        export_to_supabase(
            forecast_report=forecast_report,
            portfolio_df=top_picks,
            portfolio_return=port_exp_return,
            portfolio_vol=port_vol,
            portfolio_sharpe=port_sharpe,
            options_composites=options_composites,
            extra_records=extra_records,
        )
    except Exception as exc:  # noqa: BLE001
        export_error = exc
        print(f"  • Factor export failed: {redact_secrets(exc)}")
    # Options composites are published for the desk. Propose/place stays HITL —
    # see DESK_RUNBOOK.md (no auto mleg from main.py).

    # 5. Paper DCA + tax-aware ledger (load/save lots; propose TLH sells).
    #    A price-feed failure must not fail the weekly factor export above.
    paper_error = None
    if run_paper_portfolio_step is not None and not top_picks.empty:
        print("--- PAPER PORTFOLIO STEP ---")
        try:
            summary = run_paper_portfolio_step(top_picks, beta_profiles=beta_profiles)
        except Exception as exc:
            print(f"  • Paper portfolio step failed: {redact_secrets(exc)}")
            summary = None
            paper_error = exc
        if summary:
            print(f"  • Strategy value : ${summary.get('strategy_value', 0):,.2f}")
            print(f"  • VOO value      : ${summary.get('voo_value', 0):,.2f}")
            print(f"  • Net taxable    : ${summary.get('net_taxable', 0):,.2f}")
            print(f"  • Run count      : {summary.get('run_count', 0)}")

    if export_error is not None or paper_error is not None:
        sys.exit(1)


if __name__ == "__main__":
    main()
