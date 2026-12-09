#!/usr/bin/env python3
"""
Walk-forward ETF selector backtest.

Default: compound each holding window with production Target_Weight (Σ w_i r_i).
Ablation: --equal-weight uses the mean of ticker compounded returns.
Costs: --cost-bps one-way equity bps on dollars traded at rebalance.
Periods: --period FULL|COVID|... from config.BACKTEST_PERIODS / BACKTEST_PERIODS.md.

Research-card benchmarks: VOO, JEPI, VOO_JEPI_50_50, VGT (see config.RESEARCH_BENCHMARKS).

A rebalance that raises is recorded Status=error with a NaN strategy return and
is excluded from metrics. It is not a 0% window. --fail-on-error (default on
for HOLD_OUT and FULL) exits non-zero when any window errors.

HOLD_OUT and FULL also exit when ALFRED vintages are unavailable. CPIAUCSL,
M2SL, and INDPRO are not filled from revised FRED unless --allow-revised-macro
is passed. summary.json records macro_vintage_source as alfred_live,
alfred_cache, or revised_fallback.

Factor tilts: scoring multiplies each forecast by config.FACTOR_TILTS.
--no-tilts sets every tilt to 1.0 for that run only and does not edit the
dict in config.py. summary.json records the factor_tilts mapping used.

tune: HOLD_OUT is tune=False and is the out-of-sample report card. FULL is
the pre-lock development span (tune=True). A tune=False run loads
data/research_card/locked_knobs.json, writes frozen_knobs on summary.json,
and refuses in-run knob updates. --allow-unlocked-knobs runs when config.py
has drifted from that file; fitting stays off. The CLI default period stays
FULL so --smoke and callers that omit --period keep the development window.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

import pandas as pd

import config
from modules.backtest_returns import (
    apply_cost_ladder,
    net_period_return,
    normalize_weights,
    portfolio_period_detail,
)
from modules.data_ingestion import (
    fetch_all_data,
    fetch_macro_vintages,
    macro_vintage_source,
)
from modules.dynamic_beta_estimator import (
    aggregate_kalman_snapshots,
    kalman_run_snapshot,
    run_kalman_filter_regressions,
)
from modules.factor_forecaster import generate_factor_forecasts
from modules.fund_scorer import score_and_rank_funds
from modules.point_in_time import (
    apply_delist_to_prices,
    apply_delist_to_returns,
    apply_ticker_renames_to_prices,
    backtest_tickers,
    ken_french_asof,
    macro_asof,
    survivorship_complete,
    universe_asof,
    warn_incomplete_survivorship,
)
from modules.research_card import (
    holding_window_return,
    metrics_payload,
    required_benchmark_tickers,
    write_json,
)
from modules.research_knobs import (
    KnobFreeze,
    ResearchKnobsFrozen,
    applied_knobs,
    assert_knobs_still_frozen,
    fit_research_knobs,
    prepare_knob_freeze,
    report_card_banner,
    snapshot_research_knobs,
)
from modules.research_exits import (
    decide_exit,
    evaluate_month_scores,
    exit_confirmation_assumptions,
    forecast_only_exit,
    periods_per_year_from_holds,
    resolve_exit_rule,
    summarize_exit_diagnostics,
)
from modules.walkforward_metrics import (
    calculate_sharpe_ratio_from_period_rf,
    exclude_error_windows,
    holding_window_rf_series,
    periods_per_year_from_step,
)


def resolve_period(
    period_id: Optional[str],
    start_date: Optional[str],
    end_date: Optional[str],
    rebalance_step_months: Optional[int],
) -> tuple[str, str, Optional[str], int, bool]:
    """Return (period_id, start, end|None, step_months, tune_allowed)."""
    if period_id:
        key = period_id.upper()
        if key not in config.BACKTEST_PERIODS:
            known = ", ".join(sorted(config.BACKTEST_PERIODS))
            raise SystemExit(f"Unknown --period {period_id!r}. Choose from: {known}")
        spec = config.BACKTEST_PERIODS[key]
        return (
            key,
            start_date or spec["start"],
            end_date if end_date is not None else spec.get("end"),
            int(rebalance_step_months or spec.get("rebalance_step_months") or config.FORECAST_HORIZON_MONTHS),
            bool(spec.get("tune", True)),
        )
    return (
        "CUSTOM",
        start_date or config.BACKTEST_PERIODS[config.BACKTEST_DEFAULT_PERIOD]["start"],
        end_date if end_date is not None else config.BACKTEST_PERIODS[config.BACKTEST_DEFAULT_PERIOD].get("end"),
        int(rebalance_step_months or config.FORECAST_HORIZON_MONTHS),
        True,
    )


def resolve_tune_flag(period_id: str, tune: bool | None) -> bool:
    """Period flag when the caller did not pass ``tune`` explicitly."""
    if tune is not None:
        return bool(tune)
    key = str(period_id).upper()
    spec = config.BACKTEST_PERIODS.get(key)
    if not spec:
        return True
    return bool(spec.get("tune", True))


_PERIODS_REQUIRING_ALFRED = frozenset({"HOLD_OUT", "FULL"})


def resolve_factor_tilts(*, no_tilts: bool = False) -> dict[str, float]:
    """Return the factor tilts this run will apply.

    The default path reads ``config.FACTOR_TILTS`` at call time. ``no_tilts``
    forces every entry to 1.0 and does not write that mapping back into config.
    """
    live = {str(key): float(value) for key, value in config.FACTOR_TILTS.items()}
    if no_tilts:
        return {key: 1.0 for key in live}
    return live


@contextmanager
def _apply_run_factor_tilts(tilts: dict[str, float], *, no_tilts: bool) -> Iterator[None]:
    """Point scoring at ``tilts`` when ``--no-tilts`` is set.

    The default path leaves ``config.FACTOR_TILTS`` in place, so
    ``score_and_rank_funds`` reads that dict. The original object is restored
    before this generator returns, including when scoring raises.
    """
    if not no_tilts:
        yield
        return
    saved = config.FACTOR_TILTS
    config.FACTOR_TILTS = tilts
    try:
        yield
    finally:
        config.FACTOR_TILTS = saved


def _require_alfred_vintages(
    period_id: str,
    source: str,
    allow_revised_macro: bool,
) -> None:
    """HOLD_OUT and FULL must not silently copy revised CPI, M2, or INDPRO."""
    key = str(period_id).upper()
    if key not in _PERIODS_REQUIRING_ALFRED:
        return
    if source != "revised_fallback" or allow_revised_macro:
        return
    raise SystemExit(
        f"Refusing to run {key}: ALFRED vintages are unavailable "
        "(macro_vintage_source=revised_fallback). CPIAUCSL, M2SL, and INDPRO "
        "would use revised FRED values, so a revision published after the "
        "decision date stays inside the window. Set FRED_API_KEY and cache "
        "data/macro_vintages.csv, or pass --allow-revised-macro to run that "
        "fallback on purpose."
    )


def run_walkforward_backtest(
    start_date: str = "2019-01-31",
    end_date: Optional[str] = "2024-06-30",
    initial_capital: float = None,
    max_holdings: int = None,
    rebalance_step_months: int = 3,
    risk_free_rate: float = None,
    *,
    equal_weight: bool = False,
    cost_bps_one_way: float = None,
    period_id: str = "CUSTOM",
    universe: Optional[list[str]] = None,
    cost_sensitivity: bool = False,
    artifact_dir: Optional[str | Path] = None,
    fail_on_error: Optional[bool] = None,
    allow_revised_macro: bool = False,
    no_tilts: bool = False,
    tune: Optional[bool] = None,
    allow_unlocked_knobs: bool = False,
    locked_knobs_path: Optional[str | Path] = None,
    exit_rule: Optional[str] = None,
) -> pd.DataFrame:
    """Walk-forward the ETF sleeve.

    ``tune`` defaults to the period's flag (``False`` for HOLD_OUT). A
    tune=False run freezes research knobs: it loads the lockfile, records
    ``frozen_knobs`` on the summary, and refuses in-run updates.

    ``exit_rule``: ``calendar_3m`` | ``signal_with_confirmation`` |
    ``signal_forecast_only`` (default from ``config.RESEARCH_EXIT_RULE``).
    """
    tune_flag = resolve_tune_flag(period_id, tune)
    freeze = prepare_knob_freeze(
        tune=tune_flag,
        period_id=period_id,
        allow_unlocked_knobs=allow_unlocked_knobs,
        lock_path=Path(locked_knobs_path) if locked_knobs_path is not None else None,
    )
    with applied_knobs(freeze.apply_knobs):
        return _execute_walkforward(
            start_date,
            end_date,
            initial_capital,
            max_holdings,
            rebalance_step_months,
            risk_free_rate,
            equal_weight=equal_weight,
            cost_bps_one_way=cost_bps_one_way,
            period_id=period_id,
            universe=universe,
            cost_sensitivity=cost_sensitivity,
            artifact_dir=artifact_dir,
            fail_on_error=fail_on_error,
            allow_revised_macro=allow_revised_macro,
            no_tilts=no_tilts,
            tune_flag=tune_flag,
            freeze=freeze,
            exit_rule=exit_rule,
        )


def _portfolio_expected_3m_asof(
    asof_date: pd.Timestamp,
    holdings: list[str],
    weights: pd.Series,
    returns_df: pd.DataFrame,
    factors: pd.DataFrame,
    macro: pd.DataFrame,
    vintages: Any,
    *,
    equal_weight: bool,
    factor_tilts: dict[str, float],
    no_tilts: bool,
    max_holdings: int,
) -> float:
    """Point-in-time portfolio expected 3M return for current holdings."""
    if not holdings:
        return float("nan")
    hist_returns = returns_df.loc[:asof_date]
    cols = [c for c in holdings if c in hist_returns.columns]
    if not cols:
        return float("nan")
    try:
        hist_candidates = hist_returns.loc[:, cols]
        hist_factors = ken_french_asof(factors, asof_date)
        hist_macro = macro_asof(vintages, asof_date, market=macro)
        beta_profiles = run_kalman_filter_regressions(hist_candidates, hist_factors)
        forecast_report = generate_factor_forecasts(hist_factors, hist_macro)
        with _apply_run_factor_tilts(factor_tilts, no_tilts=no_tilts):
            top_picks_df, _tb, scores_df = score_and_rank_funds(
                beta_profiles,
                forecast_report,
                prices=hist_candidates,
                max_holdings=max_holdings,
            )
        if scores_df is None or scores_df.empty:
            return float("nan")
        scored = scores_df.set_index("Ticker")
        if equal_weight:
            w = pd.Series(1.0 / len(cols), index=cols, dtype=float)
        else:
            w = normalize_weights(weights, tickers=cols)
        mu = 0.0
        w_sum = 0.0
        for t, wt in w.items():
            if t not in scored.index or float(wt) <= 0:
                continue
            mu += float(wt) * float(scored.loc[t, "Total_Expected_Return_3M"])
            w_sum += float(wt)
        if w_sum <= 0:
            return float("nan")
        return mu / w_sum if abs(w_sum - 1.0) > 1e-9 else mu
    except Exception:  # noqa: BLE001 — exit check must not kill the window
        return float("nan")


def _execute_walkforward(
    start_date: str = "2019-01-31",
    end_date: Optional[str] = "2024-06-30",
    initial_capital: float = None,
    max_holdings: int = None,
    rebalance_step_months: int = 3,
    risk_free_rate: float = None,
    *,
    equal_weight: bool = False,
    cost_bps_one_way: float = None,
    period_id: str = "CUSTOM",
    universe: Optional[list[str]] = None,
    cost_sensitivity: bool = False,
    artifact_dir: Optional[str | Path] = None,
    fail_on_error: Optional[bool] = None,
    allow_revised_macro: bool = False,
    no_tilts: bool = False,
    tune_flag: bool = True,
    freeze: KnobFreeze | None = None,
    exit_rule: Optional[str] = None,
) -> pd.DataFrame:
    if freeze is None:
        raise RuntimeError("walk-forward knob freeze was not prepared")
    if initial_capital is None:
        initial_capital = float(config.RESEARCH_ETF_CAPITAL_USD)
    if max_holdings is None:
        max_holdings = config.MAX_HOLDINGS
    if cost_bps_one_way is None:
        cost_bps_one_way = float(
            getattr(config, "RESEARCH_EQUITY_COST_BPS_ONE_WAY", config.BACKTEST_EQUITY_COST_BPS_ONE_WAY)
        )
    if risk_free_rate is None:
        risk_free_rate = float(getattr(config, "RESEARCH_RISK_FREE_RATE", 0.03))
    if fail_on_error is None:
        # Report-card windows must not publish a Sharpe flattered by failed fits.
        fail_on_error = str(period_id).upper() in {"HOLD_OUT", "FULL"}
    exit_rule_resolved = resolve_exit_rule(exit_rule)
    exit_meta = exit_confirmation_assumptions(exit_rule=exit_rule_resolved)
    factor_tilts = resolve_factor_tilts(no_tilts=no_tilts)
    # Sole in-run fitting hook. No grid search runs today. A later tuner must
    # pass its chosen knobs here; tune=False raises instead of applying them.
    fit_research_knobs(tune_flag, None)

    periods_per_year = periods_per_year_from_step(rebalance_step_months)
    horizon_label = f"{rebalance_step_months}M"
    mode = "equal-weight ablation" if equal_weight else "production Target_Weight"
    traded_universe = backtest_tickers(universe)
    sens_bps = tuple(
        float(x)
        for x in getattr(
            config, "BACKTEST_EQUITY_COST_SENSITIVITY_BPS", (0.0, 5.0, 10.0)
        )
    )
    bench_tickers = required_benchmark_tickers()
    bench_specs = config.RESEARCH_BENCHMARKS

    # Same history window as fetch_all_data, not the backtest start: training
    # rows need vintages from before the first rebalance. Resolve the source
    # before the price download so HOLD_OUT / FULL can refuse without one.
    vintages = fetch_macro_vintages()
    vintage_source = macro_vintage_source(vintages)
    _require_alfred_vintages(period_id, vintage_source, allow_revised_macro)

    print("=" * 70)
    print(
        f"WALK-FORWARD BACKTEST [{period_id}] tune={tune_flag} "
        f"({start_date} → {end_date or 'latest'})"
    )
    print(report_card_banner(period_id, tune=tune_flag, headline_oos=freeze.headline_oos))
    if freeze.headline_oos:
        print("headline_oos=True")
    _print_knob_freeze(freeze)
    print(f"Holding / rebalance step: {rebalance_step_months} months | mode: {mode}")
    print(f"Exit rule: {exit_rule_resolved}")
    if no_tilts:
        print(
            "Factor tilts: every factor 1.0 for this run (--no-tilts). "
            "config.py defaults unchanged."
        )
    else:
        tilt_bits = ", ".join(f"{name}={value:g}" for name, value in factor_tilts.items())
        print(f"Factor tilts: {tilt_bits}")
    print(f"Equity cost: {cost_bps_one_way:.1f} bps one-way on traded notional")
    print(f"ETF sleeve capital: ${initial_capital:,.2f}")
    if abs(float(cost_bps_one_way)) < 1e-12:
        print(
            "NOTE: 0 bps is the research-optimistic baseline — not a silent free-fill claim. "
            f"Run --cost-sensitivity for {sens_bps} bps ladder."
        )
    print(f"Universe size: {len(traded_universe)}")
    print(
        "Point-in-time candidates: universe_asof "
        "(listed ≥12 months, not delisted; "
        "data/etf_universe_history.csv + data/etf_universe_delisted.csv)"
    )
    survivorship_ok = survivorship_complete()
    warn_incomplete_survivorship()
    print(
        "Point-in-time macro: macro_asof on ALFRED vintages for CPIAUCSL, M2SL, INDPRO; "
        "T10Y2Y, BAA10Y, VIXCLS, DCOILWTICO, DTWEXBGS, DFII10, STLFSI4 stay on the FRED slice"
    )
    print(f"macro_vintage_source={vintage_source}")
    if vintage_source == "revised_fallback":
        print(
            "NOTE: ALFRED vintages were not loaded. CPIAUCSL, M2SL, and INDPRO "
            "use revised FRED values for this run."
        )
    print(f"Benchmarks: {', '.join(bench_specs)}")
    print("=" * 70)

    all_etfs = list(set(traded_universe + bench_tickers + ["VTI", "SPY", "VOO"]))
    prices, factors, macro = fetch_all_data(all_etfs)

    print("Benchmark coverage:")
    for ticker in bench_tickers:
        if ticker in prices.columns:
            print(f"  • {ticker}: missing={int(prices[ticker].isna().sum())}")
        else:
            print(f"  • {ticker}: NOT IN DATA")

    def _to_timestamp_index(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if isinstance(out.index, pd.PeriodIndex):
            out.index = out.index.to_timestamp()
        else:
            out.index = pd.to_datetime(out.index)
        return out

    prices = _to_timestamp_index(prices)
    factors = _to_timestamp_index(factors)
    macro = _to_timestamp_index(macro)

    looks_like_prices = bool((prices.iloc[0].abs() > 1.0).any())
    if looks_like_prices:
        prices = apply_delist_to_prices(prices)
        # Continuous successor series → returns → split at rename month.
        returns_df = prices.pct_change().dropna(how="all")
        returns_df = apply_ticker_renames_to_prices(returns_df)
    else:
        returns_df = prices.copy()
    returns_df = apply_delist_to_returns(returns_df)

    all_dates = returns_df.index
    end_ts = pd.Timestamp(end_date) if end_date else all_dates.max()
    rebalance_dates = all_dates[(all_dates >= start_date) & (all_dates <= end_ts)]

    min_dates = 2 if exit_rule_resolved != "calendar_3m" else rebalance_step_months + 1
    if len(rebalance_dates) < min_dates:
        print("Not enough date points to execute walk-forward steps.")
        _refuse_if_knobs_moved(freeze)
        return pd.DataFrame()

    first = rebalance_dates[0]
    cover = float(returns_df.loc[:first].notna().iloc[-1].mean()) if len(returns_df) else 0.0
    print(f"Universe column coverage at {first.strftime('%Y-%m')}: {cover:.1%}")

    strategy_value = float(initial_capital)
    bench_values = {bid: float(initial_capital) for bid in bench_specs}
    prev_weights: Optional[pd.Series] = None
    history: list[dict[str, Any]] = []
    kalman_runs: list[dict[str, Any]] = []
    max_hold = int(exit_meta["max_hold_months"])
    trail_m = int(exit_meta["trailing_months"])
    conf_cutoff = float(exit_meta["confirmation_cutoff"])
    dd_thr = float(exit_meta["drawdown_threshold"])
    fo_n = int(exit_meta["forecast_only_n"])
    fo_thr = float(exit_meta["forecast_only_threshold"])
    blend_weights = dict(exit_meta["weights"])
    calendar_step = (
        rebalance_step_months
        if exit_rule_resolved == "calendar_3m"
        else int(exit_meta["calendar_step_months"])
    )

    i = 0
    n_dates = len(rebalance_dates)
    while i < n_dates - 1:
        if exit_rule_resolved == "calendar_3m" and i + calendar_step >= n_dates:
            break
        current_date = rebalance_dates[i]

        hist_returns = returns_df.loc[:current_date]
        # Ken French month T is not available at month-end T (publication lag).
        hist_factors = ken_french_asof(factors, current_date)
        # Revised CPI / M2 / industrial production: last ALFRED print released
        # by this month. Unrevised market series stay on macro.loc[:current_date].
        hist_macro = macro_asof(vintages, current_date, market=macro)

        # Drop names that were not listed (and seasoned) or were already delisted.
        eligible = set(universe_asof(current_date)) & set(traded_universe)
        candidate_cols = [c for c in hist_returns.columns if str(c).upper() in eligible]

        top_picks_df = pd.DataFrame()
        selected_tickers: list[str] = []
        errored = False
        error_message = ""
        if candidate_cols:
            try:
                hist_candidates = hist_returns.loc[:, candidate_cols]
                beta_profiles = run_kalman_filter_regressions(hist_candidates, hist_factors)
                snap = kalman_run_snapshot(beta_profiles)
                if snap is not None:
                    snap["rebalance_date"] = current_date.strftime("%Y-%m")
                    kalman_runs.append(snap)
                forecast_report = generate_factor_forecasts(hist_factors, hist_macro)
                with _apply_run_factor_tilts(factor_tilts, no_tilts=no_tilts):
                    top_picks_df, _top_betas_df, _scores_df = score_and_rank_funds(
                        beta_profiles,
                        forecast_report,
                        prices=hist_candidates,
                        max_holdings=max_holdings,
                    )
                selected_tickers = (
                    top_picks_df["Ticker"].tolist() if not top_picks_df.empty else []
                )
            except ResearchKnobsFrozen:
                raise
            except Exception as e:  # noqa: BLE001 — a failed fit is not a 0% return
                print(f"Warning on {current_date.strftime('%Y-%m-%d')}: {e}")
                errored = True
                error_message = str(e)
                selected_tickers = []
                top_picks_df = pd.DataFrame()
                prev_weights = None

        exit_reason = "calendar"
        holding_months = calendar_step
        hero_exit_flag = 0
        forecast_only_exit_flag = 0
        conf_blend = float("nan")
        expected_at_exit = float("nan")

        if exit_rule_resolved == "calendar_3m":
            holding_dates = rebalance_dates[i + 1 : i + 1 + calendar_step]
            next_i = i + calendar_step
            exit_reason = "calendar"
            holding_months = int(len(holding_dates))
        else:
            # Signal path: extend month-by-month until confirmation / forecast-only / max.
            w_hold = (
                top_picks_df.set_index("Ticker")["Target_Weight"]
                if selected_tickers and not top_picks_df.empty
                else pd.Series(dtype=float)
            )
            wealth = 1.0
            wealth_path: list[float] = [1.0]
            strat_monthlies: list[float] = []
            voo_monthlies: list[float] = []
            expected_series: list[float] = []
            hold_end_offset = 1
            exit_reason = "end_of_data"
            for k in range(1, max_hold + 1):
                if i + k >= n_dates:
                    hold_end_offset = k - 1
                    exit_reason = "end_of_data"
                    break
                month_date = rebalance_dates[i + k]
                if selected_tickers and not top_picks_df.empty and not errored:
                    mret = returns_df.loc[[month_date], selected_tickers]
                    detail_m = portfolio_period_detail(
                        mret, w_hold, equal_weight=equal_weight
                    )
                    month_r = float(detail_m.gross_return)
                else:
                    month_r = 0.0
                voo_r = 0.0
                if "VOO" in returns_df.columns:
                    vr = returns_df.loc[month_date, "VOO"]
                    voo_r = float(vr) if pd.notna(vr) else 0.0
                strat_monthlies.append(month_r)
                voo_monthlies.append(voo_r)
                wealth *= 1.0 + month_r
                wealth_path.append(wealth)

                exp = _portfolio_expected_3m_asof(
                    month_date,
                    selected_tickers,
                    w_hold,
                    returns_df,
                    factors,
                    macro,
                    vintages,
                    equal_weight=equal_weight,
                    factor_tilts=factor_tilts,
                    no_tilts=no_tilts,
                    max_holdings=max_holdings,
                )
                expected_series.append(exp)
                scores = evaluate_month_scores(
                    expected_3m=exp if exp == exp else 0.0,
                    strategy_monthly=strat_monthlies,
                    voo_monthly=voo_monthlies,
                    wealth_path=wealth_path,
                    weights=blend_weights,
                    trailing_months=trail_m,
                    drawdown_threshold=dd_thr,
                )
                conf_blend = float(scores["blend"])
                expected_at_exit = float(scores["expected_3m"])
                hero_fire = decide_exit(
                    "signal_with_confirmation",
                    scores=scores,
                    recent_expected_3m=expected_series,
                    months_held=k,
                    max_hold_months=max_hold,
                    cutoff=conf_cutoff,
                )[0]
                fo_fire = forecast_only_exit(
                    expected_series, n=fo_n, threshold=fo_thr
                )
                should, reason = decide_exit(
                    exit_rule_resolved,
                    scores=scores,
                    recent_expected_3m=expected_series,
                    months_held=k,
                    max_hold_months=max_hold,
                    cutoff=conf_cutoff,
                    forecast_only_n=fo_n,
                    forecast_only_threshold=fo_thr,
                )
                hold_end_offset = k
                if should:
                    exit_reason = reason
                    hero_exit_flag = 1 if hero_fire or reason == "confirmation" else 0
                    forecast_only_exit_flag = 1 if fo_fire else 0
                    if reason == "forecast_only":
                        forecast_only_exit_flag = 1
                    if reason == "confirmation":
                        hero_exit_flag = 1
                    break
                # Track latent flags even when this rule did not fire yet.
                if k == max_hold:
                    exit_reason = "max_hold"
                    hero_exit_flag = 1 if hero_fire else 0
                    forecast_only_exit_flag = 1 if fo_fire else 0
            if hold_end_offset < 1:
                break
            holding_dates = rebalance_dates[i + 1 : i + 1 + hold_end_offset]
            holding_months = int(len(holding_dates))
            next_i = i + hold_end_offset
            # Latent comparison: would the other rule have exited this window?
            if exit_rule_resolved == "signal_with_confirmation":
                forecast_only_exit_flag = 1 if forecast_only_exit(
                    expected_series, n=fo_n, threshold=fo_thr
                ) else int(forecast_only_exit_flag)
            elif exit_rule_resolved == "signal_forecast_only":
                # Recompute final blend for hero flag comparison on this window.
                if expected_series:
                    last_scores = evaluate_month_scores(
                        expected_3m=expected_series[-1] if expected_series[-1] == expected_series[-1] else 0.0,
                        strategy_monthly=strat_monthlies,
                        voo_monthly=voo_monthlies,
                        wealth_path=wealth_path,
                        weights=blend_weights,
                        trailing_months=trail_m,
                        drawdown_threshold=dd_thr,
                    )
                    conf_blend = float(last_scores["blend"])
                    hero_exit_flag = 1 if decide_exit(
                        "signal_with_confirmation",
                        scores=last_scores,
                        recent_expected_3m=expected_series,
                        months_held=holding_months,
                        max_hold_months=max_hold,
                        cutoff=conf_cutoff,
                    )[0] else 0

        cost = 0.0
        turnover = 0.0
        gross = 0.0
        window_warnings: tuple[str, ...] = ()
        if errored:
            strat_ret = float("nan")
            gross = float("nan")
            turnover = float("nan")
            cost = float("nan")
        elif selected_tickers and not top_picks_df.empty and len(holding_dates) > 0:
            period_returns = returns_df.loc[holding_dates, selected_tickers]
            weights = top_picks_df.set_index("Ticker")["Target_Weight"]
            detail = portfolio_period_detail(
                period_returns, weights, equal_weight=equal_weight
            )
            gross = detail.gross_return
            window_warnings = detail.warnings
            w_new = normalize_weights(weights)
            if equal_weight:
                w_new = pd.Series(1.0 / len(selected_tickers), index=selected_tickers, dtype=float)
            strat_ret, cost, turnover = net_period_return(
                gross, w_new, prev_weights, one_way_bps=cost_bps_one_way
            )
            prev_weights = w_new
        else:
            strat_ret = 0.0

        if len(holding_dates) == 0:
            break

        row: dict[str, Any] = {
            "Rebalance_Date": current_date.strftime("%Y-%m"),
            "Holding_Window": (
                f"{holding_dates[0].strftime('%Y-%m')} to {holding_dates[-1].strftime('%Y-%m')}"
            ),
            "Holding_Start": holding_dates[0].strftime("%Y-%m"),
            "Holding_End": holding_dates[-1].strftime("%Y-%m"),
            "Holding_Months": holding_months,
            "Exit_Rule": exit_rule_resolved,
            "Exit_Reason": exit_reason,
            "Confirmation_Blend": conf_blend,
            "Expected_3M_At_Exit": expected_at_exit,
            "Hero_Exit_Flag": int(hero_exit_flag),
            "Forecast_Only_Exit_Flag": int(forecast_only_exit_flag),
            "Top_Picks": ", ".join(selected_tickers),
            f"Strategy_Return_{horizon_label}": strat_ret,
            "Gross_Return": gross,
            "Turnover": turnover,
            "Cost": cost,
            "Warnings": "; ".join(window_warnings),
            "Status": "error" if errored else "ok",
            "Error": error_message,
        }
        if errored:
            print(
                f"Rebalance failed on {current_date.strftime('%Y-%m-%d')}: {error_message}. "
                "Window excluded from metrics."
            )
        elif window_warnings:
            print(f"Warning on {current_date.strftime('%Y-%m-%d')}: {row['Warnings']}")

        if not errored:
            strategy_value *= 1 + strat_ret
        row["Strategy_Value"] = strategy_value

        for bid, spec in bench_specs.items():
            br = holding_window_return(returns_df, holding_dates, spec["weights"])
            bench_values[bid] *= 1 + br
            row[f"{bid}_Return_{horizon_label}"] = float(br)
            row[f"{bid}_Value"] = bench_values[bid]

        history.append(row)
        i = next_i

    results_df = pd.DataFrame(history)
    if results_df.empty:
        _refuse_if_knobs_moved(freeze)
        return results_df

    if exit_rule_resolved != "calendar_3m" and "Holding_Months" in results_df.columns:
        hold_vals = [
            int(x)
            for x in pd.to_numeric(results_df["Holding_Months"], errors="coerce").dropna()
        ]
        periods_per_year = periods_per_year_from_holds(
            hold_vals, fallback_step=rebalance_step_months
        )

    rf_monthly = factors["RF"] if "RF" in factors.columns else None
    period_rf, rf_source = holding_window_rf_series(
        results_df["Holding_Start"],
        results_df["Holding_End"],
        rf_monthly,
        fallback_annual=risk_free_rate,
        periods_per_year=periods_per_year,
    )
    results_df["Period_RF"] = period_rf.to_numpy()

    metric_df = exclude_error_windows(results_df)
    n_error_windows = int(len(results_df) - len(metric_df))

    ret_col = f"Strategy_Return_{horizon_label}"
    peer = config.RESEARCH_HEADLINE_PEER
    peer_col = f"{peer}_Return_{horizon_label}"

    turnover = (
        pd.to_numeric(metric_df["Turnover"], errors="coerce").dropna()
        if "Turnover" in metric_df.columns
        else pd.Series(dtype=float)
    )
    costs = (
        pd.to_numeric(metric_df["Cost"], errors="coerce").dropna()
        if "Cost" in metric_df.columns
        else pd.Series(dtype=float)
    )
    exit_diag = summarize_exit_diagnostics(
        metric_df.to_dict(orient="records") if len(metric_df) else [],
        hit_rate_vs_peer=None,
    )
    strat_summary = metrics_payload(
        metric_df[ret_col] if ret_col in metric_df.columns else pd.Series(dtype=float),
        initial_capital=initial_capital,
        risk_free_rate=risk_free_rate,
        periods_per_year=periods_per_year,
        benchmark_returns=metric_df[peer_col] if peer_col in metric_df.columns else None,
        extra={
            "avg_turnover": float(turnover.mean()) if len(turnover) else 0.0,
            "total_costs": float(costs.sum()) if len(costs) else 0.0,
            "cost_bps_one_way": float(cost_bps_one_way),
            "coverage": cover,
            "equal_weight": bool(equal_weight),
            "n_windows": int(len(results_df)),
            "n_error_windows": n_error_windows,
            "risk_free_source": rf_source,
            "exit_rule": exit_rule_resolved,
            "exit_diagnostics": exit_diag,
        },
    )
    # Refresh hit rate into diagnostics after metrics_payload computes it.
    exit_diag = summarize_exit_diagnostics(
        metric_df.to_dict(orient="records") if len(metric_df) else [],
        hit_rate_vs_peer=strat_summary.get("hit_rate_vs_benchmark"),
    )
    strat_summary["exit_diagnostics"] = exit_diag
    strat_summary["sharpe"] = calculate_sharpe_ratio_from_period_rf(
        metric_df[ret_col] if ret_col in metric_df.columns else pd.Series(dtype=float),
        metric_df["Period_RF"] if len(metric_df) else pd.Series(dtype=float),
        periods_per_year,
    )

    bench_summaries: dict[str, dict[str, Any]] = {}
    for bid in bench_specs:
        col = f"{bid}_Return_{horizon_label}"
        bench_returns = metric_df[col] if col in metric_df.columns else pd.Series(dtype=float)
        bench_summaries[bid] = metrics_payload(
            bench_returns,
            initial_capital=initial_capital,
            risk_free_rate=risk_free_rate,
            periods_per_year=periods_per_year,
        )
        bench_summaries[bid]["sharpe"] = calculate_sharpe_ratio_from_period_rf(
            bench_returns,
            metric_df["Period_RF"] if len(metric_df) else pd.Series(dtype=float),
            periods_per_year,
        )

    print("\n" + "=" * 80)
    print("RISK-ADJUSTED PERFORMANCE COMPARISON (ETF sleeve)")
    print("=" * 80)

    rows_print = [
        (
            "Model Strategy (ETF)",
            strat_summary["final_value"],
            strat_summary["total_return"],
            strat_summary["ann_vol"],
            strat_summary["sharpe"],
            strat_summary["max_drawdown"],
        )
    ]
    for bid, spec in bench_specs.items():
        s = bench_summaries[bid]
        rows_print.append(
            (
                f"{bid} — {spec['label']}",
                s["final_value"],
                s["total_return"],
                s["ann_vol"],
                s["sharpe"],
                s["max_drawdown"],
            )
        )

    metrics_summary = pd.DataFrame(
        rows_print,
        columns=[
            "Asset / Strategy",
            "Final Value ($)",
            "Total Return (%)",
            "Ann. Volatility (%)",
            "Sharpe Ratio",
            "Max Drawdown (%)",
        ],
    )
    show = metrics_summary.copy()
    show["Final Value ($)"] = show["Final Value ($)"].map(lambda v: f"${v:,.2f}")
    show["Total Return (%)"] = show["Total Return (%)"].map(lambda v: f"{100 * v:+.2f}%")
    show["Ann. Volatility (%)"] = show["Ann. Volatility (%)"].map(lambda v: f"{100 * v:.2f}%")
    show["Sharpe Ratio"] = show["Sharpe Ratio"].map(lambda v: f"{v:.2f}")
    show["Max Drawdown (%)"] = show["Max Drawdown (%)"].map(lambda v: f"{100 * v:.2f}%")
    print(show.to_string(index=False))

    print(
        f"\nHit rate vs {peer}: {_fmt_pct(strat_summary.get('hit_rate_vs_benchmark'))} | "
        f"excess total vs {peer}: {_fmt_pct(strat_summary.get('excess_total_vs_benchmark'))}"
    )
    print(
        f"Avg turnover={strat_summary['avg_turnover']:.3f} | "
        f"total costs deducted={strat_summary['total_costs']:.4%} "
        f"@ {cost_bps_one_way:.1f} bps one-way"
    )
    kalman_summary = aggregate_kalman_snapshots(kalman_runs)
    if kalman_summary is not None:
        print(
            f"Kalman obs mode={kalman_summary['obs_variance_mode']} "
            f"seed={kalman_summary['seed_months']}m | "
            f"avg noise={kalman_summary['avg_obs_variance']:.6g} | "
            f"avg month-to-month |Δβ|={kalman_summary['avg_month_to_month_beta_change']:.6g} "
            f"over {kalman_summary['n_rebalances']} rebalance(s)"
        )
    print(
        f"n_error_windows={n_error_windows} "
        "(failed rebalances excluded from Sharpe, drawdown, and turnover)"
    )
    print(
        f"Sharpe RF source={rf_source} "
        f"(average Ken French RF inside each holding window; "
        f"flat {risk_free_rate:.2%} annual only as fallback)"
    )
    print(f"macro_vintage_source={vintage_source}")
    print(report_card_banner(period_id, tune=tune_flag, headline_oos=freeze.headline_oos))
    if not tune_flag:
        print(
            "tune=False: research knobs are frozen for this run "
            "(frozen_knobs in summary.json; in-run fitting is refused)."
        )

    if cost_sensitivity and "Gross_Return" in metric_df.columns and len(metric_df):
        ladder = apply_cost_ladder(
            metric_df["Gross_Return"],
            metric_df["Turnover"],
            sens_bps,
            initial_capital=initial_capital,
            risk_free_rate=risk_free_rate,
            periods_per_year=periods_per_year,
            period_rf=metric_df["Period_RF"],
        )
        print("\n" + "=" * 80)
        print("EQUITY COST SENSITIVITY (same gross path / turnover; 0 / 5 / 10 bps)")
        print("=" * 80)
        show_l = ladder.copy()
        show_l["final_value"] = show_l["final_value"].map(lambda v: f"${v:,.2f}")
        show_l["total_return"] = show_l["total_return"].map(lambda v: f"{v*100:+.2f}%")
        show_l["total_costs"] = show_l["total_costs"].map(lambda v: f"{v:.4%}")
        show_l["avg_turnover"] = show_l["avg_turnover"].map(lambda v: f"{v:.3f}")
        show_l["sharpe"] = show_l["sharpe"].map(lambda v: f"{v:.2f}")
        print(show_l.to_string(index=False))
        results_df.attrs["cost_sensitivity"] = ladder

    print("=" * 80 + "\n")

    results_df.attrs["period_id"] = period_id
    results_df.attrs["coverage"] = cover
    results_df.attrs["strategy_summary"] = strat_summary
    results_df.attrs["benchmark_summaries"] = bench_summaries
    results_df.attrs["horizon_label"] = horizon_label
    results_df.attrs["periods_per_year"] = periods_per_year
    results_df.attrs["initial_capital"] = initial_capital
    results_df.attrs["risk_free_rate"] = risk_free_rate
    results_df.attrs["risk_free_source"] = rf_source
    results_df.attrs["period_rf"] = (
        metric_df["Period_RF"] if len(metric_df) and "Period_RF" in metric_df.columns else None
    )
    results_df.attrs["cost_bps_one_way"] = cost_bps_one_way
    results_df.attrs["start_date"] = start_date
    results_df.attrs["end_date"] = end_date
    results_df.attrs["n_error_windows"] = n_error_windows
    results_df.attrs["survivorship_complete"] = bool(survivorship_ok)
    results_df.attrs["kalman"] = kalman_summary
    results_df.attrs["macro_vintage_source"] = vintage_source
    results_df.attrs["factor_tilts"] = factor_tilts
    results_df.attrs["no_tilts"] = bool(no_tilts)
    results_df.attrs["exit_rule"] = exit_rule_resolved
    results_df.attrs["exit_confirmation"] = exit_meta
    results_df.attrs["exit_diagnostics"] = exit_diag
    _refuse_if_knobs_moved(freeze)
    knob_fields = freeze.summary_fields()
    results_df.attrs["tune"] = knob_fields["tune"]
    results_df.attrs["headline_oos"] = knob_fields["headline_oos"]
    results_df.attrs["frozen_knobs"] = knob_fields["frozen_knobs"]
    results_df.attrs["knob_lock"] = knob_fields["knob_lock"]

    if artifact_dir:
        _write_period_artifacts(Path(artifact_dir), period_id, results_df)

    if fail_on_error and n_error_windows:
        raise SystemExit(
            f"{n_error_windows} rebalance window(s) failed during {period_id}. "
            "Those windows are excluded from metrics (strategy return is NaN, not 0%). "
            "Refusing to finish because fail-on-error is set "
            "(default for HOLD_OUT and FULL; pass --no-fail-on-error to keep going)."
        )

    return results_df


def _write_period_artifacts(artifact_dir: Path, period_id: str, results_df: pd.DataFrame) -> None:
    out = Path(artifact_dir) / period_id
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        "period_id": period_id,
        "start": results_df.attrs.get("start_date"),
        "end": results_df.attrs.get("end_date"),
        "coverage": results_df.attrs.get("coverage"),
        "n_error_windows": results_df.attrs.get("n_error_windows", 0),
        "etf": results_df.attrs.get("strategy_summary"),
        "benchmarks": results_df.attrs.get("benchmark_summaries"),
        "horizon_label": results_df.attrs.get("horizon_label"),
        "cost_bps_one_way": results_df.attrs.get("cost_bps_one_way"),
        "survivorship_complete": bool(
            results_df.attrs.get("survivorship_complete")
            if results_df.attrs.get("survivorship_complete") is not None
            else survivorship_complete()
        ),
        "kalman": results_df.attrs.get("kalman"),
        "macro_vintage_source": results_df.attrs.get("macro_vintage_source"),
        "factor_tilts": results_df.attrs.get("factor_tilts"),
        "no_tilts": bool(results_df.attrs.get("no_tilts", False)),
        "fixed_income_factors": bool(getattr(config, "FIXED_INCOME_FACTORS", False)),
        "tune": _summary_tune(period_id, results_df),
        "headline_oos": _summary_headline_oos(period_id, results_df),
        "frozen_knobs": _summary_frozen_knobs(period_id, results_df),
        "knob_lock": results_df.attrs.get("knob_lock"),
        "exit_rule": results_df.attrs.get("exit_rule"),
        "exit_confirmation": results_df.attrs.get("exit_confirmation"),
        "exit_diagnostics": results_df.attrs.get("exit_diagnostics"),
    }
    # JSON first (smaller / less brittle on some artifact mounts); CSV best-effort.
    write_json(out / "summary.json", summary)
    try:
        results_df.to_csv(out / "steps.csv", index=False)
    except OSError as e:  # noqa: BLE001 — keep run alive if artifact FS flakes
        fallback = Path("artifacts") / "walkforward" / period_id
        fallback.mkdir(parents=True, exist_ok=True)
        results_df.to_csv(fallback / "steps.csv", index=False)
        write_json(fallback / "summary.json", summary)
        print(f"WARNING: steps.csv write failed ({e}); wrote fallback under {fallback}")
    print(f"Wrote ETF artifacts under {out}")


def _summary_tune(period_id: str, results_df: pd.DataFrame) -> bool:
    if "tune" in results_df.attrs:
        return bool(results_df.attrs["tune"])
    return resolve_tune_flag(period_id, None)


def _summary_headline_oos(period_id: str, results_df: pd.DataFrame) -> bool:
    if "headline_oos" in results_df.attrs:
        return bool(results_df.attrs["headline_oos"])
    return str(period_id).upper() == "HOLD_OUT"


def _summary_frozen_knobs(period_id: str, results_df: pd.DataFrame):
    if "frozen_knobs" in results_df.attrs:
        return results_df.attrs["frozen_knobs"]
    if _summary_tune(period_id, results_df):
        return None
    return snapshot_research_knobs()


def _print_knob_freeze(freeze: KnobFreeze) -> None:
    if freeze.tune:
        return
    if freeze.knob_lock_override:
        drifted = ", ".join(freeze.knob_drift) or "(none)"
        print(
            "WARNING: --allow-unlocked-knobs is set and config.py differs from "
            f"{freeze.lock_display} on: {drifted}. "
            "This run uses the live knobs, so it is not the locked report card. "
            "In-run fitting is still refused."
        )
        return
    if freeze.lock_written:
        print(
            f"Wrote {freeze.lock_display} from the current config.py knobs. "
            "Treat that file as the HOLD_OUT lock as of this run. "
            "It is not a reconstruction of knobs from before 2024-07-31. "
            "In-run fitting is refused."
        )
        return
    print(
        f"Research knobs frozen from {freeze.lock_display} "
        "(config.py matches the lock). In-run fitting is refused."
    )


def _refuse_if_knobs_moved(freeze: KnobFreeze) -> None:
    try:
        assert_knobs_still_frozen(freeze)
    except ResearchKnobsFrozen as exc:
        raise SystemExit(str(exc)) from exc


def _fmt_pct(x: Any) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "n/a"
    if v != v:
        return "n/a"
    return f"{100 * v:+.2f}%"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--period",
        default=config.BACKTEST_DEFAULT_PERIOD,
        help=f"Period id from config.BACKTEST_PERIODS (default {config.BACKTEST_DEFAULT_PERIOD})",
    )
    parser.add_argument("--start", default=None, help="Override period start YYYY-MM-DD")
    parser.add_argument("--end", default=None, help="Override period end YYYY-MM-DD")
    parser.add_argument(
        "--capital",
        type=float,
        default=None,
        help=f"ETF sleeve capital (default research {config.RESEARCH_ETF_CAPITAL_USD})",
    )
    parser.add_argument("--max-holdings", type=int, default=None)
    parser.add_argument("--step-months", type=int, default=None, help="Override rebalance step")
    parser.add_argument(
        "--equal-weight",
        action="store_true",
        help="Ablation: mean of ticker returns instead of Target_Weight",
    )
    parser.add_argument(
        "--cost-bps",
        type=float,
        default=None,
        help="One-way equity cost bps (default RESEARCH_EQUITY_COST_BPS_ONE_WAY)",
    )
    parser.add_argument(
        "--cost-sensitivity",
        action="store_true",
        help="After one walk-forward, report 0/5/10 bps ladder on the same gross/turnover path",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Fast end-to-end check on a tiny liquid universe (still real data; not demo)",
    )
    parser.add_argument(
        "--artifact-dir",
        default=None,
        help="If set, write steps.csv + summary.json under <dir>/<PERIOD>/",
    )
    parser.add_argument(
        "--fail-on-error",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Exit non-zero when a rebalance window errors. "
            "Default: on for HOLD_OUT and FULL, off for other periods. "
            "--no-fail-on-error keeps the partial result."
        ),
    )
    parser.add_argument(
        "--no-tilts",
        action="store_true",
        help=(
            "Set every FACTOR_TILTS entry to 1.0 for this run only. "
            "Does not edit config.py. summary.json records factor_tilts."
        ),
    )
    parser.add_argument(
        "--allow-revised-macro",
        action="store_true",
        help=(
            "HOLD_OUT and FULL exit when ALFRED vintages are unavailable, "
            "so CPIAUCSL, M2SL, and INDPRO are not filled from revised FRED. "
            "Pass this to run that fallback on purpose. summary.json records "
            "macro_vintage_source=revised_fallback."
        ),
    )
    parser.add_argument(
        "--allow-unlocked-knobs",
        action="store_true",
        help=(
            "tune=False (HOLD_OUT) loads data/research_card/locked_knobs.json and "
            "exits when config.py differs. Pass this to run with the live knobs "
            "anyway. In-run fitting stays off, and the summary records the drift."
        ),
    )
    parser.add_argument(
        "--exit-rule",
        default=None,
        choices=("calendar_3m", "signal_with_confirmation", "signal_forecast_only"),
        help=(
            "Holding exit rule (default: config.RESEARCH_EXIT_RULE). "
            "Hero=signal_with_confirmation; aggressive ablation=signal_forecast_only; "
            "legacy=calendar_3m."
        ),
    )
    args = parser.parse_args()

    period_id, start, end, step, tune = resolve_period(
        args.period, args.start, args.end, args.step_months
    )
    universe = None
    if args.smoke:
        universe = ["SPY", "QQQ", "IWM", "XLK", "XLF", "XLE", "XLV", "VTI", "VGT", "VOO", "JEPI"]
        if args.period == config.BACKTEST_DEFAULT_PERIOD and args.start is None:
            period_id, start, end, step, tune = resolve_period(
                "COVID", args.start, args.end, args.step_months
            )
        print(f"SMOKE mode: universe={universe} period={period_id}")

    run_walkforward_backtest(
        start_date=start,
        end_date=end,
        initial_capital=args.capital,
        max_holdings=args.max_holdings,
        rebalance_step_months=step,
        equal_weight=args.equal_weight,
        cost_bps_one_way=args.cost_bps,
        period_id=period_id,
        universe=universe,
        cost_sensitivity=bool(args.cost_sensitivity),
        artifact_dir=args.artifact_dir,
        fail_on_error=args.fail_on_error,
        allow_revised_macro=bool(args.allow_revised_macro),
        no_tilts=bool(args.no_tilts),
        tune=tune,
        allow_unlocked_knobs=bool(args.allow_unlocked_knobs),
        exit_rule=args.exit_rule,
    )


if __name__ == "__main__":
    main()
