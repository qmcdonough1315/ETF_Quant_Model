# Paper Portfolio & Tax-Aware DCA Strategy

## Objective
Simulate — and for weekly **buys**, execute on Alpaca paper — a weekly paper account that dollar-cost averages **~$3,846.15** (`$50,000 ÷ 13`) into each Sunday model run’s target weights, while applying a tax-aware exit policy, HIFO lot selection, and wash-sale-safe tax-loss harvesting (TLH). Equity buy proposals/orders live in `modules/etf_orders.py` + `place_equity_order`; HIFO/TLH **sells** remain ledger-side.

Model overview: [`README.md`](README.md). Options sleeve narrative: [`OPTIONS_BOOK.md`](OPTIONS_BOOK.md).

### Research after-tax path (separate from live paper)

Walk-forward Research card metrics stay **pre-tax by default** (`tax_model: off`). Shared TLH decision helpers live in `modules/backtest_tax.py` (no Alpaca) so a future ETF-leg after-tax pack can reuse the same HIFO / wash / harvest rules. Pack flag `--with-tlh` is **off by default**; when enabled it labels federal-only research rates (**LT 23.8%**, **ST 40.8%**) under `assumptions.tax_rates`. State (e.g. VA 5.75%) is an optional `tax_scenario: federal_plus_state` only — not the hero default. Options remain pre-tax in v1. **These are research assumptions only — not legal or tax advice.**

The broader paper book is **$100k**:
- **$50k** ETF factor sleeve (13-week DCA ladder)
- **$25k** short-options / vol sleeve (defined-risk; see `modules/options_sleeve.py` / `OPTIONS_BOOK.md`)
- **$25k** cash-engine margin reserve (weekly top yield)

## Capital schedule (ETF sleeve)
- **Inception / catch-up start:** `2026-09-20` model run (inclusive). Earlier runs are ignored.
- On each model `execution_date` on/after inception, schedule fills for the **next business-day open**.
- Deploy **`ETF_TARGET_CAPITAL_USD / DCA_WEEKS`** (~$3,846.15) across that run’s `Target_Weight` vector (fractional shares allowed).
- In parallel, deploy the same weekly amount into **VOO** (benchmark sleeve).
- Undeployed ETF capital during the ramp (`etf_float_remaining`) parks in the cash/yield engine but is **earmarked for future DCA** — not options margin.
- After week 13 the ETF sleeve is fully invested; week 14+ only rotates via tax / model rules.
- Track lot-level cost basis, open/close dates, and mark-to-market value.

## Holding & exit policy (factor sleeve only)
Lots are evaluated once they clear a **~3-month / 91-day** minimum hold. Eligible lots are processed in **least unrealized $ gain first** order (highest cost basis first at a common mark — HIFO):

1. **Loss + model no longer allocates to the ticker** → sell (harvest). Ticker enters a 30-day wash-sale restriction (including substantially identical peers).
2. **Loss + model still allocates** → sell and **immediately rotate** proceeds into a same-category peer that is not wash-sale restricted. When factor betas are available, the substitute is the eligible peer with the smallest Euclidean distance in `(Mkt, SMB, HML, RMW, CMA, WML)` beta space.
3. **Gain + holding period < 365 days** → hold for long-term treatment, **unless** cumulative harvested losses are large enough to offset the gain **and** the model no longer allocates to the name. If selling, least-gain / highest-basis lots go first.
4. **Gain + holding period ≥ 365 days + no allocation** → sell as a long-term gain (again HIFO / least-gain first).
5. **VOO sleeve** is buy-and-hold for benchmark purity (no TLH).
6. **Still allocated, but open factor lots are above target notional** (weight × factor-sleeve value, including factor cash) and the lot has cleared the minimum hold → sell only the excess shares, least-gain / highest-basis first. The unsold slice stays open on the original lot (same cost per share and open date). Trim proceeds buy underweight names up to their target unless a wash-sale ban or a missing price blocks the buy; leftover dollars stay in factor cash. A name the model dropped still uses the full-lot exits above, and a loss that is still allocated is still rotated out as a whole lot.

### Example
Week-1 QQQ lot at $100 basis and week-12 QQQ lot at $200 basis: if the model drops QQQ for SPY after both lots are eligible, sell the **$200** lot first so the low-basis winner can keep seasoning toward LTCG when policy allows.

## Dashboard tiles (ETF / Factor tab)
- Factor strategy: cumulative % return, portfolio value, cost basis
- VOO DCA: cumulative % return, portfolio value, cost basis
- Asset-mix benchmark sleeve
- Tax ledger: cumulative realized gains/losses, net taxable, cumulative unrealized gains/losses
- Options / vol sleeve panel (Phase 1 rules + signal examples)
- ETF float remaining during the 13-week ramp

## Persistence (model repo)
Weekly `main.py` calls `modules/paper_portfolio.py` after portfolio construction and inserts that week's summary into Supabase table `paper_portfolio` (see `supabase_paper_portfolio.sql`). The call passes the Kalman beta profiles so a harvest can rotate into the closest same-sleeve peer.

**Multi-week continuity (Wave B #2):** apply `supabase_paper_ledger_continuity.sql`, then the weekly step loads/saves:
- `paper_lots` — open and closed tax lots
- `paper_wash_sales` — active wash-sale dates
- `paper_ledger_state` — cash, cumulative realized P&amp;L, `run_count`

`main.py` feeds active wash restrictions (including substantially identical peers) into `score_and_rank_funds` before MVO. Empty DB → empty ledger (no demo lots).

**TLH sells (Wave B #6):** after each week the ledger emits equity **sell proposals** (`propose_tlh_sells`). Default is propose-and-confirm (`PAPER_AUTO_PLACE_SELLS = False`). Set that flag True only for paper auto-place with `confirm=True`.

**Reconcile (Wave B #5):**

```bash
PYTHONPATH=. python3 scripts/reconcile_paper_book.py
```

Compares latest model weights, open `paper_lots`, and Alpaca paper equity positions; exits non-zero on material drift.

The Quirk Macro Factor tab may still replay historical `factor_predictions.portfolio_weights` with Yahoo daily opens via `src/lib/paper-portfolio.server.ts` for UI history.
