# Options / Volatility Paper Sleeve (cheat sheet)

Full MBA-friendly narrative: **[`OPTIONS_BOOK.md`](OPTIONS_BOOK.md)**. Broker details: [`ALPACA.md`](ALPACA.md). ETF model: [`README.md`](README.md). Kill-switch: [`RISK_POLICY.md`](RISK_POLICY.md).

## Role
Express **shorts** and modest **long extension** without changing the long-only ETF MVO. Capital: **$25k** options buying power + **$25k** cash-engine margin reserve.

## Phase 1 universe
Liquid ETF options: SPY, QQQ, IWM, and major sector ETFs (`PHASE1_OPTIONABLE_ETFS` in `modules/options_sleeve.py`).

## Signal map (factor composite × IV Rank)
| Regime | Condition | Structure |
|---|---|---|
| Q1 | High composite, IVR ≥ 30% (prefer ≥ 50%) | Bull put spread · ~25Δ · 30–45 DTE |
| Q2 | Low composite, IVR elevated | Bear call spread · ~25Δ · 30–45 DTE |
| Q3 | Neutral composite, IVR elevated | Iron condor · ~18Δ wings |
| Q4 | IVR < 30% | Skip short premium (stand aside — do **not** buy cheap vol) |
| Missing IVR | No history | Fail closed (`skip_missing_iv`) |

**Phase 1:** sell rich IVR credit structures only. **Phase 2** long-vol is docs-only.

## Risk controls
- Defined-risk only (no naked shorts in Phase 1)
- Take profit at 50% of credit; stop at 2× credit
- Per-name margin ≤ 2% of the $100k book; per-sector ≤ 12% of options+cash
- Liquidity caps by ticker (tighter on sector SPDRs) — see `OPTIONS_LIQUIDITY_BY_TICKER`
- Ex-div / pin ops: [`OPTIONS_RISK_OPS.md`](OPTIONS_RISK_OPS.md)
- Options stress must fit inside the $25k cash reserve
- Never pull capital from the ETF sleeve
- **Combined NAV drawdown ≥ 15% → kill-switch** (halt new short premium; ≈20% on ETF+options with 25% cash). Soft yellow at 10%. Env override: `QUIRK_KILL_SWITCH=1`
- Desk HITL: [`DESK_RUNBOOK.md`](DESK_RUNBOOK.md)

## IV Rank data (live, no demo)
- **Definition (v1):** ~30 DTE ATM IV = average of call and put Black–Scholes IVs from mid prices.
- **Bootstrap:** ThetaData free-tier EOD (`run_iv_bootstrap.py`) → `option_iv_history` (see `supabase_option_iv_history.sql`).
- **Databento (OPRA EOD NBBO):** cost-gated `cbbo-1m` last 10m of RTH → ATM IV (`modules/databento_iv_bootstrap.py`). Estimate first: `scripts/databento_iv_cost_estimate.py`. Pull: `scripts/run_databento_iv_bootstrap.py` with `DATABENTO_API_KEY` (stays under ~$125 free credits via budget packs / day-by-day `get_cost`).
- **Refresh:** `scripts/refresh_option_iv_history.py` — weekday evening IV-only Actions job (`.github/workflows/iv_refresh.yml`, 03:30 UTC = 22:30 EST / 23:30 EDT) plus Sunday weekly step when `THETADATA_API_KEY` is set. Settled EOD append only (no demo IV; not the factor/composite pipeline).
- **Coverage / XLRE gaps:** `scripts/report_iv_coverage.py`
- **Ongoing:** desk must never invent IVR; missing → skip.
- **Composite:** Cross-sectional z-score of Phase 1 ETF `Total_Expected_Return_3M` exported as `factor_predictions.data_type = options_composite`.

## Fills / costs
- Package credit prefers sell@bid / buy@ask; working limit softens by `OPTIONS_FILL_CREDIT_FRACTION` (≈0.92). See OPTIONS_BOOK § Mid → limit.
- Equity walk-forward: `--cost-sensitivity` for 0/5/10 bps ladder.

## Research backtest
```bash
PYTHONPATH=. python3 run_options_sleeve_backtest.py --from-supabase
# Strict research sticker (default): IVR ≥ OPTIONS_BACKTEST_REQUIRE_IVR_ABOVE (30)
PYTHONPATH=. python3 run_options_sleeve_backtest.py --regime-gate strict
# Ablation: no IVR floor on new premium entries
PYTHONPATH=. python3 run_options_sleeve_backtest.py --regime-gate off
```

Pack runs honor the same gate via `scripts/run_walkforward_period_pack.py --regime-gate` or
`OPTIONS_BACKTEST_REGIME_GATE` in `config.py`. Skip ledgers record `ivr_gate` when entry is blocked.

## Code
- Python: `modules/options_sleeve.py`, `modules/options_orders.py`, `modules/options_sleeve_backtest.py`, `modules/thetadata_iv_bootstrap.py`, `modules/databento_iv_bootstrap.py`, `modules/options_composite.py`, constants in `config.py`
- Dashboard: `OptionsSleevePanel` + `OptionsTradeDesk` + `options-sleeve-rules.ts` / `options-orders.ts`
