# ETF Quant Model

A practical guide to the long-only ETF factor book: what it predicts, how it sizes positions, how it executes, and how we judge whether it works.

**Allocator one-pager:** [`EXECUTIVE_SUMMARY.md`](EXECUTIVE_SUMMARY.md).  
**Risk / kill-switch (15% combined DD):** [`RISK_POLICY.md`](RISK_POLICY.md).

**Audience:** Someone who knows Black–Scholes, linear algebra, and multivariate calculus, but may not live in factor investing, Kalman filters, or options volatility every day. Companion docs: [`OPTIONS_BOOK.md`](OPTIONS_BOOK.md) (options / vol sleeve), [`PAPER_PORTFOLIO.md`](PAPER_PORTFOLIO.md) (DCA + tax ledger), [`ALPACA.md`](ALPACA.md) (paper brokerage).

---

## 1. What this system is trying to do

Think of the ETF model as a **forecasting and portfolio construction engine**, not a day trader.

1. **Estimate** how sensitive each ETF is to a small set of systematic risk factors (market, size, value, profitability, investment, momentum).
2. **Forecast** those factor premiums over the next **~3 months**.
3. **Score** each ETF: expected return ≈ (factor exposures × forecasted premiums) + a shrunk residual (“alpha”).
4. **Optimize** a long-only portfolio (max Sharpe) with concentration caps.
5. **Execute** via a paper ledger: weekly DCA into target weights, with tax-aware exits, plus a separate options sleeve that *does not* short the ETF book.

Capital design for the full Quirk Macro paper book (**$100k**):

| Sleeve | Capital | Job |
|---|---|---|
| ETF factor book | $50k | Long-only multi-factor ETF portfolio, DCA’d over 13 weeks |
| Options / vol | $25k | Defined-risk short premium / modest long extension |
| Cash / margin reserve | $25k | Yield parking + options stress buffer |

The ETF sleeve never funds options margin. Options never change the long-only MVO constraints.

---

## 2. Intuition: factors before Kalman

### 2.1 Why factors at all?

A single ETF’s return can be written, roughly, as:

\[
R_i - R_f \approx \alpha_i + \beta_{i,\text{Mkt}}\,f_{\text{Mkt}} + \beta_{i,\text{SMB}}\,f_{\text{SMB}} + \cdots + \varepsilon_i
\]

If you believe the \(f\)’s (factor premiums) are somewhat predictable over a 3-month horizon, and you can estimate the \(\beta\)’s, you can rank ETFs by expected excess return without forecasting every ticker in isolation.

### 2.2 Fama–French 5 + Carhart (what each letter means)

We use Ken French’s monthly research factors (`modules/data_ingestion.py`):

| Factor | Code | Plain-English meaning |
|---|---|---|
| Market excess | `Mkt_RF` | Equity market return minus the risk-free rate |
| Size | `SMB` | Small stocks minus big stocks (“Small Minus Big”) |
| Value | `HML` | Cheap (high book-to-market) minus expensive (“High Minus Low”) |
| Profitability | `RMW` | Robust operating profitability minus weak (“Robust Minus Weak”) |
| Investment | `CMA` | Conservative asset growth minus aggressive (“Conservative Minus Aggressive”) |
| Momentum | `WML` | Recent winners minus losers (“Winners Minus Losers”; Carhart) |

**Mental model:** these are *long–short research portfolios*, not products you buy. An ETF’s **beta** to `HML` answers: “When value stocks outperform growth, how much does this ETF tend to move with that spread?”

Config tilts (`FACTOR_TILTS` in `config.py`) deliberately overweight value (`HML`), investment (`CMA`), and momentum (`WML`) in the scoring step when those premiums are in the forecast.

### 2.3 Alpha (the leftover)

\(\alpha_i\) is whatever average excess return is **not** explained by the six factors. In live scoring we **shrink** it toward the cross-sectional mean (`ALPHA_SHRINKAGE_WEIGHT = 0.75`) so one noisy residual does not dominate the portfolio.

---

## 3. Dynamic betas: Ridge seed + Kalman filter

Static OLS betas assume exposures are constant. Sector and style exposures drift. We estimate a **time-varying** state vector

\[
\theta_t = (\alpha_t,\ \beta_{\text{Mkt},t},\ \beta_{\text{SMB},t},\ \beta_{\text{HML},t},\ \beta_{\text{RMW},t},\ \beta_{\text{CMA},t},\ \beta_{\text{WML},t})^\top
\]

in `modules/dynamic_beta_estimator.py`.

### 3.1 Kalman filter in one paragraph

A Kalman filter is a recursive estimator for a hidden state that evolves slowly and is observed noisily.

- **State equation (how betas wander):** \(\theta_t = \theta_{t-1} + w_t\) with tiny process noise (we use a random-walk transition).
- **Observation equation (what we see):** \(R_{i,t}-R_{f,t} = x_t^\top \theta_t + v_t\), where \(x_t\) stacks \(1\) and the six factor returns that month.

Each month the filter **predicts** the next state, then **updates** using the new residual. If you know the Kalman gain from a filtering course: when observation noise is large relative to process noise, betas move slowly (our setting).

### 3.2 Why Ridge first?

Factor returns are correlated. Plain OLS on a short window can explode coefficients (multicollinearity). We:

1. Fit **RidgeCV** on the first ~12 months (L2 penalty chosen by cross-validation).
2. Use that coefficient vector as the Kalman **initial state**.

Ridge is the usual \(\ell_2\)-regularized least squares: \(\min_\beta \|y-X\beta\|^2 + \lambda\|\beta\|^2\). It shrinks collinear directions without dropping factors.

### 3.3 What the live score uses

For each ETF we take a short exponentially weighted average of the **latest** Kalman states (last three months, EWM), then compute:

\[
\mathbb{E}[R_i]_{3\text{m}} \approx \underbrace{\beta_i^\top (\text{tilted factor forecasts})}_{\text{factor piece}} + \underbrace{\text{shrunk }\alpha_i}_{\text{residual piece}}
\]

That is `Total_Expected_Return_3M` in `modules/fund_scorer.py`.

---

## 4. Forecasting factor premiums

`modules/factor_forecaster.py` trains a **LightGBM** multi-output regressor:

- **Targets:** compounded forward 3-month returns of each factor.
- **Features:** lagged factor returns, short rolling means, and lagged macro series from FRED (yield curve, credit spreads, CPI, VIX, USD, oil, etc.), plus a few interaction terms (e.g. stagflation-style CPI × curve).

At each weekly production run we fit on history available through “now” and predict the latest feature row. This is a supervised ML forecast of *factor* returns, not of individual ETFs.

---

## 5. Portfolio construction (long-only MVO)

`modules/portfolio_optimizer.py` turns scores into weights.

**Screens before optimization**

- Drop names where profitability beta × forecasted `RMW` is a drag.
- Cap extreme 3-month volatility unless expected return / vol clears an exception.

**Objective**

- Maximize a Sharpe-like objective over a candidate pool (~40 names), using Ledoit–Wolf shrunk covariance on monthly returns scaled to the 3-month horizon.
- Extra tilt in the objective toward positive `HML` / `CMA` exposure when those premiums are forecast positive.

**Hard constraints** (`config.py`)

| Constraint | Value | Why |
|---|---|---|
| Long-only | weights ≥ 0 | No short ETF book |
| Single-name cap | 12% | Avoid one-ticker concentration |
| Category cap | 30% | Avoid stacking near-substitutes in one sleeve |
| Min weight kept | 1% | Drop dust after optimize |
| Soft max names | 15 | Endogenous holdings count, not a forced N |

Output: `Target_Weight` vector consumed by the paper DCA / Alpaca equity propose path.

---

## 6. Universe

`ETF_CATEGORIES` in `config.py` holds **~286 ETFs across 21 sleeves** (core, mid/small, growth/value, sectors, alts, fixed income, international, etc.). Category labels also drive:

- portfolio category caps, and
- tax-loss harvest **substitutes** (closest same-sleeve peer in beta space).

Walk-forward rebalances do not treat that list as if every name had existed for the whole sample.
`data/etf_universe_history.csv` (`ticker`, `inception_date`, `delist_date`) records listing dates for the names currently in `ETF_CATEGORIES`.
`data/etf_universe_delisted.csv` (`ticker`, `name`, `category`, `inception_date`, `delist_date`, `source`) is a partial seed of documented closures. `load_etf_universe_history()` merges it, and `universe_asof(date)` keeps a ticker whose inception is at least 12 months before the rebalance and whose `delist_date` is blank or strictly after that date.
Inception dates in the survivor file are Yahoo first-trade dates (UTC). Dates in the delisted seed are the exchange first-trade date, or the prospectus effective date when that is the sourced listing date. Each delisted row names the notice it came from.
A delisted name's returns stop in the delist month. When `liquidation_value` is present on that file, the delist month uses that NAV; none of the seed rows publish a dollar NAV, so those months keep the last traded close.
Live Consumer Staples sleeve uses `RSPS` (renamed from `RHS` after the close on 2023-06-06; first session as `RSPS` on 2023-06-07). `data/etf_universe_history.csv` keeps inception 2006-11-07 with note `renamed from RHS 2023-06`. Point-in-time lookups and stitched returns still use `RHS` before that rename date and `RSPS` from it onward (Yahoo keeps the full series under `RSPS`).
The seed is not a survivorship-free universe. Walk-forward `summary.json` sets `survivorship_complete` to false, and the backtest prints a warning, until the delisted file covers the dead names a CRSP/WRDS pull (if Georgetown access covers it) or an equivalent source would include. A blank `delist_date` means the name is still listed. A ticker that is in neither file is not eligible.

---

## 7. Execution & operating cadence

### 7.1 Weekly production path

```text
fetch prices + Ken French factors + FRED macro
        ↓
Kalman betas per ETF
        ↓
LightGBM 3M factor forecasts
        ↓
score ETFs → long-only max-Sharpe weights
        ↓
export factor_predictions (+ options composites) to Supabase
        ↓
paper portfolio step (DCA / TLH summary)
```

Entry point: `main.py`. Scheduled by `.github/workflows/weekly_run.yml` (Sundays 13:00 UTC / 9:00 AM Eastern when on EDT).

### 7.2 Paper ETF ledger (summary)

See [`PAPER_PORTFOLIO.md`](PAPER_PORTFOLIO.md) for full rules. Short version:

- Deploy ~$3,846/week (`$50k ÷ 13`) into model weights and the same into **VOO** (benchmark sleeve).
- 91-day minimum hold; HIFO / least-gain lot selection; 30-day wash-sale window.
- Harvest rotations prefer the nearest same-category peer in 6-factor beta Euclidean distance.
- Alpaca paper places **equity buys**; HIFO/TLH sells are still ledger-side (see `ALPACA.md`).

### 7.3 Options sleeve (separate)

Factor scores for Phase 1 optionable ETFs are z-scored into an **options composite** and combined with **IV Rank** to choose credit structures. Full narrative: [`OPTIONS_BOOK.md`](OPTIONS_BOOK.md).

---

## 8. How we benchmark / backtest

We do **not** judge the model by a single in-sample fit. Two related engines exist:

### 8.1 Walk-forward backtest (primary research loop)

Script: `run_walkforward_backtest.py` (shared helpers in `modules/backtest_returns.py`; also `backtest_engine.py`).

**Idea:** At rebalance date \(t\), use **only** data ≤ \(t\) to estimate betas, forecast factors, and build weights. Then hold that portfolio for the next **3 months**, record the realized return as **Σ wᵢ rᵢ** using production `Target_Weight`, advance \(t\) by 3 months, and repeat. That is the standard defense against look-ahead bias / data snooping. Use `--equal-weight` only as an ablation; `--cost-bps` applies one-way equity costs on traded notional. Research-card default is **5 bps**; use `--cost-sensitivity` for the **0 / 5 / 10 bps** ladder on the same gross/turnover path.

Revised FRED series (`CPIAUCSL`, `M2SL`, `INDPRO`) are not taken from today's vintage. `fetch_macro_vintages` downloads ALFRED prints (`realtime_start` / `realtime_end` on the FRED observations API; key in `FRED_API_KEY`, never committed) into `data/macro_vintages.csv`. `macro_asof` keeps the latest print released on or before the decision month, which is the first release until a revision is published. Unrevised market series (`T10Y2Y`, `BAA10Y`, `VIXCLS`, `DCOILWTICO`, `DTWEXBGS`, `DFII10`, `STLFSI4`) stay on the ordinary FRED slice. The vintage frame is tagged `macro_vintage_source`: `alfred_live` after a download, `alfred_cache` when `data/macro_vintages.csv` is used, or `revised_fallback` when neither is available. `HOLD_OUT` and `FULL` exit 1 on `revised_fallback` unless `--allow-revised-macro` is passed. Other periods still run and warn. `summary.json` and the printed summary record the source.

**Frozen windows:** [`BACKTEST_PERIODS.md`](BACKTEST_PERIODS.md) / `config.BACKTEST_PERIODS` (`FULL`, `HOLD_OUT`, `COVID`, `BEAR_22`, …).

**Out-of-sample headline:** `HOLD_OUT` (2024-07-31 through the latest month, `tune=False`) is the report card. `FULL` (2019-01-31 through 2024-06-30, `tune=True`) is the pre-lock span used to develop and tune knobs. Quote `HOLD_OUT` for the out-of-sample result. `BACKTEST_DEFAULT_PERIOD` stays `FULL` so `--smoke` and a run that omits `--period` keep the development window; smoke still switches that default over to `COVID`.

A `tune=False` run freezes the research knobs. It loads `data/research_card/locked_knobs.json` (a snapshot of `config.py` as of the commit that added the file, not a reconstruction of the knobs from before 2024-07-31), writes that snapshot to `summary.json` as `frozen_knobs`, and refuses in-run hyperparameter updates. If `config.py` differs from the lockfile, the run exits. `--allow-unlocked-knobs` runs with the live knobs anyway and records the drift; fitting stays off.

**Research card ($100k allocator view):** 50/50 ETF model / options book (ops reserve included in the options book). Period pack writes `period_matrix.json` for the quirkmacro.com **Research** tab. Headline metrics are **pre-tax** by default (`tax_model: off`). Optional ETF-leg TLH scaffolding lives in `modules/backtest_tax.py` with pack `--with-tlh` (off by default; federal-only LT 23.8% / ST 40.8% — research assumptions, not legal or tax advice).

**Benchmarks compound in parallel on the same holding windows:**

| Benchmark | Role |
|---|---|
| **VOO** | Primary patient beta (aligned with paper DCA) |
| **JEPI** | Peer proxy — equity + premium |
| **VOO_JEPI_50_50** | Headline peer for the 50/50 stack (same 3M rebalance) |
| **VGT** | Tech-heavy style stress |

**Reported metrics**

The out-of-sample headline is the `HOLD_OUT` report card. `FULL` is the pre-lock development span, not the number to quote after the knobs are locked.

- Ending wealth vs start capital / total return
- Annualized volatility & Sharpe of period returns. Sharpe subtracts the average Ken French RF in each holding window; `RESEARCH_RISK_FREE_RATE` (3%) is only the fallback when a window has no RF print. `summary.json` records `risk_free_source`.
- Max drawdown, hit rate vs headline peer
- Combined 50/50 book when the period pack is run

Run locally:

```bash
PYTHONPATH=. python3 run_walkforward_backtest.py --period COVID --cost-bps 5
PYTHONPATH=. python3 scripts/run_walkforward_period_pack.py --cost-bps 5
```

### 8.2 Live / paper benchmarks

On the Quirk Macro Factor tab / paper ledger:

- Factor strategy cumulative return & value vs cost basis
- Parallel **VOO DCA** sleeve (same weekly dollars, buy-and-hold — no TLH)
- Tax ledger (realized / unrealized)
- Options sleeve P&amp;L is tracked separately and must not raid ETF capital

### 8.3 What “good” means (honest criteria)

Prefer comparing **risk-adjusted** outcomes (Sharpe, drawdown behavior) and **implementation realism** (turnover, wash-sale friction, concentration) against VTI/SPY/VOO — not raw return alone. A model that beats SPY only by taking much more concentrated risk is not automatically a win.

---

## 9. Code map (ETF path)

| Path | Role |
|---|---|
| `main.py` | Weekly orchestration + Supabase export + paper step |
| `config.py` | Universe, tilts, MVO caps, paper/options constants |
| `modules/data_ingestion.py` | ETF returns, Ken French factors, FRED macro |
| `modules/dynamic_beta_estimator.py` | Ridge-seeded Kalman betas |
| `modules/factor_forecaster.py` | LightGBM 3M factor forecasts |
| `modules/fund_scorer.py` | \(\beta^\top f +\) shrunk \(\alpha\) |
| `modules/portfolio_optimizer.py` | Screens + long-only max-Sharpe |
| `modules/paper_portfolio.py` | DCA / HIFO / TLH ledger |
| `modules/backtest_tax.py` | Research TLH pure helpers + federal-only rate assumptions |
| `modules/etf_orders.py` | Alpaca equity buy proposals |
| `modules/supabase_exporter.py` | Persist predictions / weights |
| `backtest_engine.py` / `run_walkforward_backtest.py` | Historical walk-forward |
| `modules/research_knobs.py` | tune=False lockfile, frozen knobs, and the fitting hook |
| `.github/workflows/weekly_run.yml` | Scheduled production run |
| `sector_screen/` / `scripts/run_sector_screen.py` | Weekly SPDR sector RS / regime screen (report-only) |
| `requirements.txt` | Pinned runtime dependencies (Python 3.12) |

---

## 10. Setup

Python **3.12**.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

`requirements.txt` pins every third-party library the model, scripts, and workflows import. `requirements-dev.txt` adds pytest on top of those pins.

Environment variables the jobs and scripts read (never commit values):

| Variable | Used by |
|---|---|
| `SUPABASE_URL` | Factor export, paper ledger, IV history upsert |
| `SUPABASE_KEY` | Same Supabase client |
| `ALPACA_API_KEY_ID` | Paper brokerage (`ALPACA.md`; alias `APCA_API_KEY_ID`) |
| `ALPACA_API_SECRET_KEY` | Same (alias `APCA_API_SECRET_KEY`) |
| `ALPACA_API_BASE_URL` | Optional. Defaults to `https://paper-api.alpaca.markets` |
| `THETADATA_API_KEY` | ThetaData EOD ATM IV append |
| `DATABENTO_API_KEY` | Databento OPRA EOD NBBO → ATM IV (`modules/databento_iv_bootstrap.py`) |
| `ETF_IV_HISTORY_DIR` | Optional override for Databento / IV bootstrap CSV directory. When unset, uses `/Users/Quinn/Developer/ETF_Quant_Model/data/option_iv_history` if that directory exists, else repo-relative `data/option_iv_history` |
| `FRED_API_KEY` | ALFRED vintages for CPI, M2, and industrial production in backtests; DTB3 for ATM IV when the IV refresh or Databento bootstrap runs. Missing key keeps those IVs at r=0 and q=0 |

```bash
PYTHONPATH=. python -m pytest tests/ -q
```

---

## 11. Quick start

```bash
# Weekly production (needs SUPABASE_* and market data access)
python main.py

# Research backtest (production weights; see BACKTEST_PERIODS.md)
# FULL is the pre-lock development span (CLI default). HOLD_OUT is the out-of-sample headline.
PYTHONPATH=. python3 run_walkforward_backtest.py --period FULL
PYTHONPATH=. python3 run_walkforward_backtest.py --period HOLD_OUT
PYTHONPATH=. python3 run_walkforward_backtest.py --period COVID --cost-bps 5
PYTHONPATH=. python3 run_walkforward_backtest.py --period COVID --cost-sensitivity
PYTHONPATH=. python3 run_walkforward_backtest.py --smoke   # fast end-to-end on a small liquid universe
PYTHONPATH=. python3 scripts/run_walkforward_period_pack.py --smoke --skip-options --periods COVID
# Copy period_matrix.json → quirk_macro_web_dev/src/data/walkforward-period-matrix.json

# Options sleeve research backtest (real IV history only)
PYTHONPATH=. python3 run_options_sleeve_backtest.py --from-supabase

# IV refresh / coverage (Wave E) — also weekday evening via .github/workflows/iv_refresh.yml (03:30 UTC)
PYTHONPATH=. python3 scripts/refresh_option_iv_history.py --days 5
PYTHONPATH=. python3 scripts/report_iv_coverage.py

# Options HITL signal board (never places)
PYTHONPATH=. python3 scripts/propose_options_paper.py

# Unit tests (paper HIFO / DCA helpers, IV math when present)
PYTHONPATH=. python -m pytest tests/ -q

# Paper book reconcile (model ↔ Supabase ↔ Alpaca)
PYTHONPATH=. python3 scripts/reconcile_paper_book.py

# Weekly SPDR sector screen, report-only (see sector_screen/README.md)
PYTHONPATH=. python3 scripts/run_sector_screen.py --out-dir /workspace/markets/sectors/screen/
```

Desk / ops: [`DESK_RUNBOOK.md`](DESK_RUNBOOK.md), [`OPTIONS_RISK_OPS.md`](OPTIONS_RISK_OPS.md).  
Paper ledger continuity SQL: `supabase_paper_ledger_continuity.sql` (Wave B).

Secrets used by various paths (never commit values): `SUPABASE_URL`, `SUPABASE_KEY`, Alpaca paper keys (`ALPACA.md`), `THETADATA_API_KEY` (`OPTIONS_BOOK.md`), and `DATABENTO_API_KEY`. See [Setup](#10-setup).
