"""
Configuration Settings for Institutional Factor Model
"""

from datetime import date, datetime

# Universe grouped by category so portfolio construction can enforce
# single-name and category concentration limits.
ETF_CATEGORIES = {
    # Core Large Cap
    "Core Large Cap": [
        "VOO", "TCAF", "OAKM", "DSTL", "CGDV", "RSP", "SCHD", "AQEC", "IVV", "SPY",
        "VTI", "QUAL", "SPHQ", "USMV", "MOAT", "DUHP",
    ],
    # Mid Cap
    "Mid Cap": [
        "IJH", "RNIN", "COWZ", "RDIV", "VO", "MDY", "IWR",
        "IJJ", "VOE", "IWS", "DON", "RFV", "XMVM",
    ],
    # Small Cap
    "Small Cap": [
        "DFAS", "AVUV", "CALF", "IJR", "VB", "DFAT", "SCHA", "VTWO", "IWM",
        "IWN", "IWO", "SLYV", "RZV", "XSHQ", "RWJ", "DFSV",
    ],
    # Growth
    "Growth": [
        "VUG", "LSGR", "PCLG", "IWF", "SCHG", "AKRE", "MGK", "RPG", "IVW",
        "IWY", "VONG", "QQQM", "ONEQ", "LRGE",
    ],
    # Value
    "Value": [
        "BUSA", "MFSV", "VTV", "IWD", "CGCV", "RPV", "SCHV", "IVE", "VLUE",
        "AVLV", "DFLV", "FNDX", "RWL", "PWV",
    ],
    # Momentum & High Beta
    "Momentum & High Beta": [
        "MTUM", "PDP", "SPHB", "QMOM", "JMOM", "FDMO", "XMMO", "DWAS",
        "SPMO", "VFMO", "FCPI",
    ],
    # Dividend & Income Quality
    "Dividend & Income Quality": [
        "VIG", "TDVG", "DIVB", "DGRO", "SDY", "HDV", "VYM", "NOBL",
        "DGRW", "DVY", "RDVY", "SCHY", "IDV", "DIVO",
    ],
    # Technology
    "Technology": [
        "XLK", "VGT", "FTEC", "SMH", "IGV", "SOXX", "XSD", "CLOU", "CIBR", "SKYY", "QQQ",
        "FDN", "AIQ", "BOTZ", "HACK", "WCLD",
    ],
    # Health Care
    "Health Care": [
        "XLV", "VHT", "XBI", "IHI", "IBB", "IHF", "FHLC",
        "IYH", "PJP", "XHS", "BBH", "PBE",
    ],
    # Financials
    "Financials": [
        "XLF", "VFH", "KRE", "KBWB", "IAI", "KCE", "FNCL", "KBE", "IYF",
        "IAK", "KIE", "FXO", "KBWP",
    ],
    # Consumer Discretionary
    "Consumer Discretionary": [
        "XLY", "VCR", "RSPD", "XRT", "FDIS", "IYC", "CARZ", "PEJ",
        "PEZ", "ONLN", "IBUY",
    ],
    # Consumer Staples
    "Consumer Staples": [
        "XLP", "VDC", "IYK", "FSTA", "RSPS", "PBJ", "KXI", "PSL",
        "PSCC", "FXG",
    ],
    # Energy
    "Energy": [
        "XLE", "VDE", "XOP", "AMLP", "OIH", "FENY", "IYE", "FCG",
        "URA", "PXE", "XES", "IEO",
    ],
    # Industrials
    "Industrials": [
        "XLI", "VIS", "IYJ", "FIDU", "ITA", "XAR", "IYT",
        "EXI", "AIRR", "PKB", "SHLD",
    ],
    # Materials & Mining
    "Materials & Mining": [
        "XLB", "VAW", "XME", "FMAT", "LIT", "REMX", "SIL", "GDX",
        "PICK", "COPX", "GDXJ", "SLVP", "BATT",
    ],
    # Utilities, Infrastructure & Clean Energy
    "Utilities / Infra / Clean Energy": [
        "XLU", "VPU", "IDU", "IGF", "NFRA", "PAVE", "GRID", "ICLN", "TAN", "NLR",
        "JXI", "IFRA", "UTES", "ZAP", "CNRG", "PBW",
    ],
    # Real Estate
    "Real Estate": [
        "XLRE", "VNQ", "DFAR", "IYR", "FREL", "MORT", "REZ", "INDS",
        "SCHH", "RWR", "SRVR", "PPTY", "HOMZ",
    ],
    # Alternatives, Commodities & Managed Futures
    "Alts / Commodities / Managed Futures": [
        "DBC", "GSG", "GLD", "SLV", "DBMF", "KMLM", "CTA", "JGLO", "PDBC", "USO",
        "FTGC", "DBA", "IAUM", "WTMF", "FMF", "BCI",
    ],
    # Fixed Income & Credit
    "Fixed Income & Credit": [
        "BOND", "FBND", "JCPB", "MINT", "TFLR", "AGG", "BND", "SHY", "TLT", "HYG",
        "IEF", "IEI", "LQD", "VCIT", "TIP", "VTIP", "BIL", "SGOV", "EMB", "SJNK",
    ],
    # International & Emerging Markets
    "International & EM": [
        "VEA", "IEFA", "CGIC", "DFIV", "VWO", "IEMG", "CGNG", "EMMF", "EFA", "EEM",
        "AVDE", "VXUS", "IXUS", "IDEV", "EFV", "EFG", "SCZ", "EMXC", "DXJ", "EWJ", "HEFA",
    ],
    # Communication Services (new sleeve)
    "Communication Services": [
        "XLC", "VOX", "FCOM", "NXTG",
    ],
}

ETF_POPULATION = [ticker for tickers in ETF_CATEGORIES.values() for ticker in tickers]

ETF_CATEGORY_BY_TICKER = {
    ticker: category
    for category, tickers in ETF_CATEGORIES.items()
    for ticker in tickers
}

# Live ticker → (pre-rename ticker, first session under the new symbol).
# Yahoo often backfills the full series under the successor; price stitching
# and universe_asof use this map so point-in-time code still sees the legacy
# symbol before the rename date.
ETF_TICKER_RENAMES: dict[str, tuple[str, date]] = {
    "RSPS": ("RHS", date(2023, 6, 7)),
}

# Model Parameters
ALPHA_SHRINKAGE_WEIGHT = 0.75  # 75% weight to fund's alpha, 25% to the group mean
FORECAST_HORIZON_MONTHS = 3  # Holding / forecast horizon in months

# LightGBM settings for the factor-premium forecast (modules/factor_forecaster.py).
# Same values that used to be inlined on LGBMRegressor, so live fits are unchanged.
FACTOR_GBM_PARAMS = {
    "n_estimators": 200,
    "max_depth": 5,
    "learning_rate": 0.02,
    "random_state": 42,
    "verbosity": -1,
}

# Fund score uses an EWM of the latest Kalman states (modules/fund_scorer.py).
FUND_SCORE_EWM_TAIL_MONTHS = 3
FUND_SCORE_EWM_SPAN = 2

# Monthly-return window inside portfolio_optimizer._horizon_vol.
HORIZON_VOL_LOOKBACK_MONTHS = 12

# Ridge-seeded Kalman filter (modules/dynamic_beta_estimator.py)
# Random-walk transition noise on the state (alpha + factor betas).
KALMAN_TRANSITION_VARIANCE = 1e-5
# Observation noise on the seed window (never past the as-of date the caller passes):
# - "ridge_residual" (default): SSR / max(n - p_eff, 1), floored. p_eff is the
#   ridge effective degrees of freedom (trace of the hat matrix). If that trace
#   cannot be computed, fall back to p = 7 (alpha + six TARGET_FACTORS).
# - "fixed": KALMAN_OBS_VARIANCE_FIXED (legacy = 5.0).
# - "em": pykalman EM observation covariance on the seed window only.
# Default stays ridge_residual until a HOLD_OUT comparison reviews "em".
KALMAN_OBS_VARIANCE_MODE = "ridge_residual"
KALMAN_OBS_VARIANCE_FIXED = 5.0
KALMAN_OBS_VARIANCE_FLOOR = 1e-6
# Months used both to seed RidgeCV and to estimate observation noise.
# Tickers with fewer months are skipped. 12 is the previous hard-coded length.
KALMAN_SEED_MONTHS = 24

# Ken French monthly factor files for calendar month T are typically published
# early in T+1. At a month-end T decision, only factors through T-1 are known.
KEN_FRENCH_PUBLICATION_LAG_MONTHS = 1
# Calendar day Ken French usually posts the prior month's factors (early in T+1).
KEN_FRENCH_TYPICAL_RELEASE_DAY = 20

# Live weekly job staleness (modules/point_in_time.py). Ken French and macro are
# judged against per-source expected latest months from publication schedules,
# not a flat “decision month minus N” for the whole frame. Ken French: expected
# latest is decision month minus (lag+2) before KEN_FRENCH_TYPICAL_RELEASE_DAY
# on the run date, else minus (lag+1); stale when the file's newest month is
# older than that. Macro: each FRED series in MACRO_FRED_SERIES is checked with
# MACRO_PUBLICATION_LAG_MONTHS; the worst offending series is reported as
# macro:<series_id>. When FAIL_ON_STALE_DATA is true, any stale input refuses
# the run before any write; when false, Supabase export includes data_staleness
# rows. FACTOR_STALE_AFTER_MONTHS and MACRO_STALE_AFTER_MONTHS remain documented
# legacy caps and are not used by the live staleness checks.
FACTOR_STALE_AFTER_MONTHS = 2
MACRO_STALE_AFTER_MONTHS = 1

# Months after the observation month a FRED series is expected to be available
# at month-end (monthly national accounts ≈2; market/daily series resampled ≈0;
# STLFSI4 is weekly and often has no print in the young decision month yet).
MACRO_PUBLICATION_LAG_MONTHS = {
    "CPIAUCSL": 2,
    "M2SL": 2,
    "INDPRO": 2,
    "STLFSI4": 1,
}
FAIL_ON_STALE_DATA = True

# Overweight high-return value/investment factors; keep a milder momentum tilt
FACTOR_TILTS = {
    "Mkt_RF": 1.0,
    "SMB": 1.0,
    "HML": 1.5,
    "RMW": 1.0,
    "CMA": 1.5,
    "WML": 1.25,
    # Bond factors are not tilted. Unused while FIXED_INCOME_FACTORS is False.
    "TERM": 1.0,
    "DEF": 1.0,
}

# Portfolio construction (MVO)
# Single-name cap keeps any one ETF from dominating. With a 12% cap the
# mathematical floor is 9 names to fully invest; there is no forced "exactly N".
MAX_ASSET_WEIGHT = 0.12
# Category cap blocks stacking many near-substitutes from one sleeve/theme.
MAX_CATEGORY_WEIGHT = 0.30
# Drop dust weights after optimization instead of padding to a fixed count.
MIN_ASSET_WEIGHT = 0.01
# Soft upper bound on names kept after the first pass (not a target).
MAX_HOLDINGS = 15
HIGH_VOL_THRESHOLD_3M = 0.20
HIGH_VOL_SHARPE_EXCEPTION = 0.35
MVO_COV_LOOKBACK_MONTHS = 36
MVO_CANDIDATE_POOL = 40
HML_CMA_TILT_INTENSITY = 1.0

# Walk-forward research defaults (see BACKTEST_PERIODS.md)
# One-way equity cost in bps charged on each dollar traded at rebalance
# (buys and sells). Headline runs pay 5 bps. The 0/5/10 ladder is
# BACKTEST_EQUITY_COST_SENSITIVITY_BPS (--cost-sensitivity).
BACKTEST_EQUITY_COST_BPS_ONE_WAY = 5.0
BACKTEST_EQUITY_COST_SENSITIVITY_BPS = (0.0, 5.0, 10.0)
# CLI default stays FULL. --smoke and callers that omit --period treat the
# default as the development window (smoke switches to COVID only when --period
# is still this default). HOLD_OUT is the out-of-sample headline and has to be
# requested with --period HOLD_OUT. Do not flip this to HOLD_OUT without
# updating those callers.
BACKTEST_DEFAULT_PERIOD = "FULL"
# Frozen windows for Wave A research. end=None → use latest available month in data.
# tune=False freezes research knobs for that slice (HOLD_OUT is the report card).
# Every tune=True window must end before HOLD_OUT starts so a tuned run has not
# already seen the report card. Asserted at import (see below).
BACKTEST_PERIODS = {
    "FULL": {
        "start": "2019-01-31",
        "end": "2024-06-30",
        "rebalance_step_months": 3,
        "tune": True,
        "label": "Pre-lock development span through 2024-06; not the out-of-sample headline",
    },
    "HOLD_OUT": {
        "start": "2024-07-31",
        "end": None,
        "rebalance_step_months": 3,
        "tune": False,
        "label": "Out-of-sample report card — knobs frozen; do not tune after locking",
    },
    "COVID": {
        "start": "2020-01-31",
        "end": "2020-12-31",
        "rebalance_step_months": 3,
        "tune": True,
        "label": "Crash + rebound",
    },
    "BEAR_22": {
        "start": "2022-01-31",
        "end": "2022-12-31",
        "rebalance_step_months": 3,
        "tune": True,
        "label": "Inflation / rates bear",
    },
    "VOL_18": {
        "start": "2018-01-31",
        "end": "2018-12-31",
        "rebalance_step_months": 3,
        "tune": True,
        "label": "Late-cycle vol spike (check universe coverage)",
    },
    "BULL_23_24": {
        "start": "2023-01-31",
        "end": "2024-06-30",
        "rebalance_step_months": 3,
        "tune": True,
        "label": "Narrow leadership / calmer vol regime",
    },
    "THEME_3_6": {
        "start": "2019-01-31",
        "end": "2024-06-30",
        "rebalance_step_months": 6,
        "tune": True,
        "label": "6-month hold ablation vs 3-month clock, through 2024-06 (before HOLD_OUT)",
    },
}


def _coerce_period_date(value) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()


def assert_tune_periods_precede_hold_out(periods: dict | None = None) -> None:
    """Fail if any tune=True window ends on or after HOLD_OUT starts.

    Called at import so a tuned period cannot silently cover the report card.
    """
    book = BACKTEST_PERIODS if periods is None else periods
    assert "HOLD_OUT" in book and book["HOLD_OUT"].get("start"), (
        "HOLD_OUT must define a start date"
    )
    hold_start = _coerce_period_date(book["HOLD_OUT"]["start"])
    for key, spec in book.items():
        if not bool(spec.get("tune", False)):
            continue
        end = spec.get("end")
        assert end, (
            f"{key} is tune=True but has no end date; it overlaps HOLD_OUT "
            f"which starts {hold_start.isoformat()}"
        )
        end_d = _coerce_period_date(end)
        assert end_d < hold_start, (
            f"{key} is tune=True and ends {end_d.isoformat()}, which is not before "
            f"HOLD_OUT starts ({hold_start.isoformat()})"
        )


assert_tune_periods_precede_hold_out()

# ---------------------------------------------------------------------------
# Research card / walk-forward pack ($100k allocator view)
# Live paper ops may still segregate options sleeve vs margin reserve; the
# research card collapses reserve into the options book (collateral for bets).
# RESEARCH_ETF_WEIGHT / RESEARCH_OPTIONS_WEIGHT size the sleeve capital books
# used for PnL scaling — they are NOT a binding realized book-mix floor.
# Under vix_schedule, realized ETF = 1 − realized options (cash ≈ 0%).
# ---------------------------------------------------------------------------
RESEARCH_TOTAL_CAPITAL_USD = 100_000.0
RESEARCH_ETF_WEIGHT = 0.5
RESEARCH_OPTIONS_WEIGHT = 0.5
RESEARCH_ETF_CAPITAL_USD = RESEARCH_TOTAL_CAPITAL_USD * RESEARCH_ETF_WEIGHT  # $50k
RESEARCH_OPTIONS_BOOK_USD = RESEARCH_TOTAL_CAPITAL_USD * RESEARCH_OPTIONS_WEIGHT  # $50k
# Canonical equity cost for the shared research card (also run 0/5/10 ladder).
RESEARCH_EQUITY_COST_BPS_ONE_WAY = 5.0
RESEARCH_RISK_FREE_RATE = 0.03
RESEARCH_CARD_PERIODS = ("FULL", "COVID", "BEAR_22", "BULL_23_24", "HOLD_OUT")

# ---------------------------------------------------------------------------
# Live-run realism gates (same horizon as FORECAST_HORIZON_MONTHS).
# These do not change weights — they flag when assumptions look stretched so
# the desk can distrust headline expected return / Sharpe.
# ---------------------------------------------------------------------------
REALISM_FACTOR_PCTILE_LO = 0.05
REALISM_FACTOR_PCTILE_HI = 0.95
REALISM_NAME_EXPECTED_ABS = 0.15
REALISM_PORTFOLIO_EXPECTED_ABS = 0.10
# Horizon Sharpe = E[r]/σ over FORECAST_HORIZON_MONTHS (not annualized).
REALISM_HORIZON_SHARPE_MAX = 1.00
# Annualized equivalent: Sharpe_h * sqrt(12/h).
REALISM_ANN_SHARPE_MAX = 2.00
REALISM_DIVERSIFICATION_RATIO_MAX = 2.00
# Share of gross |β×f| book contribution from fade-tailwind channels
# (negative factor forecast × negative beta that still adds to μ).
REALISM_FADE_TAILWIND_SHARE_MAX = 0.45
REALISM_TILT_LIFT_MAX = 0.025
REALISM_VS_SPY_MULTIPLE_MAX = 2.50
REALISM_RISK_FREE_RATE = RESEARCH_RISK_FREE_RATE
# Benchmarks compounded on the same rebalance clock as the ETF sleeve.
# VOO_JEPI_50_50 is the headline peer for the combined 50/50 book.
RESEARCH_BENCHMARKS = {
    "VOO": {
        "label": "Primary patient beta",
        "weights": {"VOO": 1.0},
        "role": "primary",
    },
    "JEPI": {
        "label": "Peer proxy — equity + premium",
        "weights": {"JEPI": 1.0},
        "role": "peer_proxy",
    },
    "VOO_JEPI_50_50": {
        "label": "Closest twin to 50/50 ETF + premium stack",
        "weights": {"VOO": 0.5, "JEPI": 0.5},
        "role": "headline_peer",
    },
    "VGT": {
        "label": "Style stress (tech concentration)",
        "weights": {"VGT": 1.0},
        "role": "style_stress",
    },
}
RESEARCH_HEADLINE_PEER = "VOO_JEPI_50_50"

# Dynamic book mix (research allocator — not in locked_knobs.json).
# Hero: VIX knot schedule peaking 50% options at VIX 26; see modules/research_allocator.py.
RESEARCH_BOOK_MIX_MODE = "vix_schedule"  # "fixed_50_50" = legacy 50/50 blend
RESEARCH_VIX_MIX_GUIDELINE_BAND_PP = 5.0

# Signal exits (research-only — not in locked_knobs.json). See modules/research_exits.py.
# Hero: orthogonal confirmation blend. Aggressive ablation: forecast-only N=3 ≤ −1%.
# calendar_3m remains legacy ablation until a pack run explicitly requests it.
RESEARCH_EXIT_RULE = "signal_with_confirmation"  # calendar_3m | signal_with_confirmation | signal_forecast_only
RESEARCH_EXIT_CONFIRMATION_WEIGHTS = {
    "forecast_weakness": 0.40,
    "trailing_vs_voo": 0.35,
    "drawdown_gate": 0.25,
}
# COVID/BEAR_22 prior: forecast alone (≤0.40) cannot fire; not fit on HOLD_OUT.
RESEARCH_EXIT_CONFIRMATION_CUTOFF = 0.55
RESEARCH_EXIT_DRAWDOWN_THRESHOLD = -0.08  # −8% from ~3M / 63d month-end peak proxy
RESEARCH_EXIT_TRAILING_MONTHS = 3
RESEARCH_EXIT_FORECAST_ONLY_N = 3  # aggressive ablation default (N=2 = sensitivity only)
RESEARCH_EXIT_FORECAST_ONLY_THRESHOLD = -0.01  # ≤ −1% expected 3M
RESEARCH_EXIT_MAX_HOLD_MONTHS = 12
RESEARCH_EXIT_CALENDAR_STEP_MONTHS = 3

# Research TLH / after-tax (ETF leg only — not in locked_knobs.json).
# Assumption constants for research packs; not legal or tax advice.
# Hero default: tax_model off (pre-tax card); federal-only rates when enabled.
# Pack flag --with-tlh turns tax_model on; HOLD_OUT remains reporting-only.
RESEARCH_TAX_MODEL = "off"  # on | off
RESEARCH_TAX_SCENARIO = "federal_only"  # federal_only | federal_plus_state
RESEARCH_TAX_LT_FEDERAL = 0.238  # 23.8% LT effective federal
RESEARCH_TAX_ST_FEDERAL = 0.408  # 40.8% ST effective federal
RESEARCH_TAX_STATE_RATE = 0.0575  # e.g. VA — optional scenario only, not hero default

# Paper DCA + tax-aware ledger
# Ladder $50k over the ~3-month (13-week) min-hold so one vintage matures each week.
# (Paper capital still matches research ETF leg; options ops split is below.)
ETF_TARGET_CAPITAL_USD = RESEARCH_ETF_CAPITAL_USD
DCA_WEEKS = 13
WEEKLY_CONTRIBUTION_USD = ETF_TARGET_CAPITAL_USD / DCA_WEEKS  # ≈ $3,846.15
MIN_HOLD_DAYS = 91
LONG_TERM_DAYS = 365
WASH_SALE_DAYS = 30
STRATEGY_INCEPTION_DATE = "2026-09-20"
# Wave B (#6): propose TLH/HIFO equity sells by default; set True only for paper auto-place.
PAPER_AUTO_PLACE_SELLS = False
# Reconcile drift thresholds (#5)
RECONCILE_WEIGHT_DRIFT_ABS = 0.02  # 2pp vs model target weight
RECONCILE_SHARE_DRIFT_PCT = 0.05  # 5% vs paper-lot shares

# Paper options / vol sleeve (ops view: sleeve + pledged reserve).
# Research / allocator view uses RESEARCH_OPTIONS_BOOK_USD (= both).
OPTIONS_PAPER_CAPITAL_USD = 25_000.0
CASH_MARGIN_RESERVE_USD = 25_000.0
# Sanity: ops split should sum to the research options book.
assert abs(
    (OPTIONS_PAPER_CAPITAL_USD + CASH_MARGIN_RESERVE_USD) - RESEARCH_OPTIONS_BOOK_USD
) < 1e-6
OPTIONS_IVR_MIN = 30.0
OPTIONS_IVR_PREFERRED = 50.0
OPTIONS_DTE_MIN = 30
OPTIONS_DTE_MAX = 45
OPTIONS_PROFIT_TAKE_PCT = 0.50
OPTIONS_STOP_MULTIPLE = 2.0
OPTIONS_MAX_NAME_MARGIN_PCT = 0.02  # of total $100k book
OPTIONS_MAX_SECTOR_MARGIN_PCT = 0.12  # of options+cash ($50k)
# Credit limit conservatism vs mid: Alpaca mleg negative limit = credit.
# Soften mid-credit by this fraction so we do not assume mid fills.
OPTIONS_FILL_CREDIT_FRACTION = 0.92
# When bid/ask present, estimate package credit with sell@bid / buy@ask (tighter than mid).
OPTIONS_CREDIT_CONSERVATIVE_SIDE = True
# Research backtest: flat fee per contract per leg on open and close (assignment ignored v1).
OPTIONS_CONTRACT_FEE_USD = 0.65
# When IV CSV has mids but not bid/ask, synthesize a spread around stored mids for conservatism.
OPTIONS_RESEARCH_MID_HALF_SPREAD = 0.05
# Options sleeve research backtest (see run_options_sleeve_backtest.py)
OPTIONS_BACKTEST_HOLD_DTE = 37  # mid of 30–45 window
OPTIONS_BACKTEST_OTM_PCT_25D = 0.045
OPTIONS_BACKTEST_OTM_PCT_18D = 0.065
OPTIONS_BACKTEST_IV_LOOKBACK_DAYS = 365
# Skip entry / marks when latest stored IV is older than this many sessions.
OPTIONS_BACKTEST_MAX_IV_STALE_DAYS = 5
# point_in_time_ivr needs at least this many ATM IV rows in the lookback window.
OPTIONS_BACKTEST_IVR_MIN_OBS = 120
# Research strict sticker: min IV Rank to open new premium (default = production gate).
OPTIONS_BACKTEST_REQUIRE_IVR_ABOVE = OPTIONS_IVR_MIN
# off | production | strict — see run_options_sleeve_backtest.py --regime-gate
OPTIONS_BACKTEST_REGIME_GATE = "strict"

# Wave E — assignment / pin / ex-div (see OPTIONS_RISK_OPS.md)
# Block new short-call risk when an ex-div falls within this many calendar days.
OPTIONS_EX_DIV_BUFFER_DAYS = 7
# Desk must close/roll short premium before this DTE (pin / gamma risk).
OPTIONS_PIN_CLOSE_DTE = 7
# Hard refuse new proposals with DTE at or below this floor (belt + suspenders vs 30–45 window).
OPTIONS_MIN_ENTRY_DTE = 21

# Wave E — liquidity / capacity by name (max contracts, max mid-spread $, optional min OI)
# Index names looser; sector SPDRs stricter. Missing ticker → sector defaults.
OPTIONS_LIQUIDITY_INDEX_DEFAULTS = {
    "max_contracts": 8,
    "max_spread_width": 0.20,  # dollars per share on each leg mid-spread
    "min_open_interest": 100,
}
OPTIONS_LIQUIDITY_SECTOR_DEFAULTS = {
    "max_contracts": 3,
    "max_spread_width": 0.35,
    "min_open_interest": 50,
}
OPTIONS_LIQUIDITY_BY_TICKER = {
    "SPY": {"max_contracts": 10, "max_spread_width": 0.15, "min_open_interest": 500},
    "QQQ": {"max_contracts": 8, "max_spread_width": 0.20, "min_open_interest": 300},
    "IWM": {"max_contracts": 6, "max_spread_width": 0.25, "min_open_interest": 200},
    "XLK": {"max_contracts": 4, "max_spread_width": 0.30, "min_open_interest": 75},
    "XLF": {"max_contracts": 4, "max_spread_width": 0.30, "min_open_interest": 75},
    "XLE": {"max_contracts": 3, "max_spread_width": 0.35, "min_open_interest": 50},
    "XLV": {"max_contracts": 3, "max_spread_width": 0.35, "min_open_interest": 50},
    "XLI": {"max_contracts": 3, "max_spread_width": 0.35, "min_open_interest": 50},
    "XLY": {"max_contracts": 3, "max_spread_width": 0.35, "min_open_interest": 50},
    "XLP": {"max_contracts": 3, "max_spread_width": 0.35, "min_open_interest": 50},
    "XLU": {"max_contracts": 3, "max_spread_width": 0.40, "min_open_interest": 40},
    "XLB": {"max_contracts": 3, "max_spread_width": 0.40, "min_open_interest": 40},
    "XLRE": {"max_contracts": 2, "max_spread_width": 0.45, "min_open_interest": 30},
    "XLC": {"max_contracts": 3, "max_spread_width": 0.35, "min_open_interest": 50},
}

# Wave C joint risk / kill-switch (see RISK_POLICY.md)
# 50% ETF / 25% options / 25% cash → 15% book DD ≈ 20% on the risk sleeves.
RISK_COMBINED_DD_YELLOW = 0.10  # halt new short premium; review
RISK_COMBINED_DD_RED = 0.15  # primary de-risk / kill-switch
RISK_COMBINED_DD_CATASTROPHIC = 0.25
RISK_OPTIONS_LOSS_SOFT_USD = -5_000.0  # -20% of $25k options sleeve
RISK_OPTIONS_LOSS_HARD_USD = -10_000.0  # -40% of $25k
RISK_CASH_RESERVE_FLOOR_USD = 12_500.0  # 50% of $25k reserve
RISK_VIX_SOFT_HALT = 30.0
RISK_VIX_HARD_HALT = 35.0
RISK_ETF_SLEEVE_REVIEW_DD = 0.15  # review only — do not fight 3M thesis
RISK_ETF_SLEEVE_TRIM_DD = 0.25

# Macroeconomic Series (FRED Tickers)
MACRO_FRED_SERIES = {
    "T10Y2Y": "yield_curve_slope",
    "BAA10Y": "credit_spread",
    "CPIAUCSL": "cpi_inflation",
    "STLFSI4": "financial_stress",
    "M2SL": "money_supply_m2",
    "INDPRO": "industrial_prod",
    "DTWEXBGS": "usd_index",
    "DCOILWTICO": "wti_oil",
    "DFII10": "real_yield_10y",
    "VIXCLS": "vix",
}

# Revised national-accounts series. Backtests take these from ALFRED vintages
# (fetch_macro_vintages / macro_asof). The other MACRO_FRED_SERIES are market
# rates or prices and stay on the ordinary FRED slice.
MACRO_VINTAGE_SERIES = ("CPIAUCSL", "M2SL", "INDPRO")

MACRO_PCT_CHANGE_COLS = [
    "cpi_inflation",
    "money_supply_m2",
    "industrial_prod",
    "usd_index",
    "wti_oil",
]
TARGET_FACTORS = ["Mkt_RF", "SMB", "HML", "RMW", "CMA", "WML"]

# Research switch for bond and credit ETFs. Leave False until the HOLD_OUT
# comparison in data/research_card/fixed_income_factors_holdout/summary.json
# is reviewed. The checked-in summary is non-compliant until it is regenerated
# with ALFRED vintages and complete survivorship. When True, names in
# FIXED_INCOME_CATEGORY are regressed on BOND_FACTORS once TERM and DEF have
# KALMAN_SEED_MONTHS of overlap; otherwise they stay on TARGET_FACTORS.
# Alternatives stay on TARGET_FACTORS either way.
FIXED_INCOME_FACTORS = False
FIXED_INCOME_CATEGORY = "Fixed Income & Credit"
BOND_FACTORS = ["Mkt_RF", "TERM", "DEF"]

# Kalman state / score column for each factor. Equity order matches the
# historical six-beta frame.
FACTOR_STATE_COLUMNS = {
    "Mkt_RF": "beta_mkt",
    "SMB": "beta_smb",
    "HML": "beta_hml",
    "RMW": "beta_rmw",
    "CMA": "beta_cma",
    "WML": "beta_wml",
    "TERM": "beta_term",
    "DEF": "beta_def",
}
FACTOR_SCORE_COLUMNS = {
    "Mkt_RF": "Beta_Mkt",
    "SMB": "Beta_SMB",
    "HML": "Beta_HML",
    "RMW": "Beta_RMW",
    "CMA": "Beta_CMA",
    "WML": "Beta_WML",
    "TERM": "Beta_TERM",
    "DEF": "Beta_DEF",
}

# FRED inputs for modules.data_ingestion.fetch_bond_factors.
# No ICE BofA US Treasury total-return index is on FRED with history back to
# the model start (checked 2026-11-30). Nasdaq Compoundr 10-year total return
# starts 2025-07-16 and is not an ICE BofA series, so it is not used.
# Set BOND_TREASURY_TR_SERIES to an ICE BofA total-return id to prefer it when
# the downloaded history reaches `start`; otherwise TERM is the duration
# approximation on BOND_TERM_YIELD_SERIES.
BOND_TREASURY_TR_SERIES = None
BOND_CORPORATE_TR_SERIES = "BAMLCC0A0CMTRIV"
BOND_TERM_YIELD_SERIES = "DGS10"
BOND_TERM_DURATION = 8.0
# Long-history DEF proxy (Moody's BAA − 10y). Off by default: live DEF stays
# the ICE BofA corporate total-return spread. When True, fetch_bond_factors
# also builds DEF_PROXY = -DEF_PROXY_DURATION × Δ(DBAA − DGS10) for research
# walk-forward comparison only. Do not flip this on for live scoring or publish.
USE_DEF_YIELD_PROXY = False
BOND_DEF_BAA_SERIES = "DBAA"
# Assumption: duration scale for the BAA−DGS10 credit-spread proxy (same order
# as BOND_TERM_DURATION). Not calibrated; research comparison only.
DEF_PROXY_DURATION = 8.0
# Monthly 3-month bill, percent. Used only when the caller does not pass
# Ken French RF. Not an ETF, and not in ETF_POPULATION.
BOND_RF_SERIES = "TB3MS"
