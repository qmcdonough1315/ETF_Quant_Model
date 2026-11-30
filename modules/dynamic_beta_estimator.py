import warnings

import numpy as np
import pandas as pd
from pykalman import KalmanFilter
from sklearn.linear_model import RidgeCV

import config

# pykalman EM iterations when KALMAN_OBS_VARIANCE_MODE == "em".
# Only the seed window is passed in, so this never sees months after the as-of date.
_EM_ITERATIONS = 10

def state_columns_for_factors(factors: list[str]) -> list[str]:
    """Alpha plus one beta column per factor, in `factors` order."""
    missing = [f for f in factors if f not in config.FACTOR_STATE_COLUMNS]
    if missing:
        raise KeyError(f"No Kalman state column for {missing}")
    return ["alpha"] + [config.FACTOR_STATE_COLUMNS[f] for f in factors]


def factors_for_ticker(ticker: str) -> list[str]:
    """
    Factor regressors for one ETF.

    With ``FIXED_INCOME_FACTORS`` off, every name uses ``TARGET_FACTORS``.
    With it on, Fixed Income & Credit names use ``BOND_FACTORS`` and every
    other category, including alternatives, stays on ``TARGET_FACTORS``.
    The caller still has to check that TERM and DEF actually cover the seed
    window before fitting the bond set.
    """
    equity = list(config.TARGET_FACTORS)
    if not bool(getattr(config, "FIXED_INCOME_FACTORS", False)):
        return equity
    category = config.ETF_CATEGORY_BY_TICKER.get(str(ticker).upper())
    fixed = getattr(config, "FIXED_INCOME_CATEGORY", "Fixed Income & Credit")
    if category == fixed:
        return list(getattr(config, "BOND_FACTORS", ["Mkt_RF", "TERM", "DEF"]))
    return equity


_STATE_COLUMNS = state_columns_for_factors(list(config.TARGET_FACTORS))


class KalmanBetaProfiles(dict):
    """Ticker -> Kalman state frame, plus per-ticker noise diagnostics.

    Diagnostics live on the instance, not as a dict entry, so callers that
    iterate ticker frames are unchanged.
    """

    def __init__(self, *args, diagnostics=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.diagnostics = {} if diagnostics is None else diagnostics


def _seed_months() -> int:
    months = int(getattr(config, "KALMAN_SEED_MONTHS", 24))
    if months < 1:
        raise ValueError(f"KALMAN_SEED_MONTHS must be >= 1, got {months}")
    return months


def _obs_floor() -> float:
    return float(getattr(config, "KALMAN_OBS_VARIANCE_FLOOR", 1e-6))


def _parameter_count(X_seed: np.ndarray, fit_intercept: bool) -> int:
    """Alpha + factor loadings. 7 for the six-factor model with an intercept."""
    X = np.asarray(X_seed, dtype=float)
    k = 1 if X.ndim == 1 else int(X.shape[1])
    return k + (1 if fit_intercept else 0)


def _ridge_effective_df(ridge_model: RidgeCV, X_seed: np.ndarray) -> float:
    """
    Ridge effective degrees of freedom: trace of the hat matrix.

    With an unpenalized intercept this is ``1 + tr(X_c (X_c'X_c + αI)^{-1} X_c')``,
    which is the hat matrix sklearn uses when ``fit_intercept=True``.
    If that trace cannot be computed, fall back to the full parameter count
    (7 = alpha + six factors in production). That fallback is conservative:
    it removes more degrees of freedom and does not understate noise.
    """
    X = np.asarray(X_seed, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    fit_intercept = bool(getattr(ridge_model, "fit_intercept", True))
    p = _parameter_count(X, fit_intercept)
    alpha = getattr(ridge_model, "alpha_", None)
    if alpha is None:
        alpha = getattr(ridge_model, "alpha", None)
    if alpha is None:
        return float(p)
    alpha = float(np.asarray(alpha, dtype=float).reshape(-1)[0])
    k = int(X.shape[1])
    try:
        if fit_intercept:
            Xc = X - X.mean(axis=0, keepdims=True)
            gram = Xc.T @ Xc
            slopes = np.linalg.solve(gram + alpha * np.eye(k), gram)
            p_eff = 1.0 + float(np.trace(slopes))
        else:
            gram = X.T @ X
            slopes = np.linalg.solve(gram + alpha * np.eye(k), gram)
            p_eff = float(np.trace(slopes))
    except np.linalg.LinAlgError:
        return float(p)
    if not np.isfinite(p_eff):
        return float(p)
    return float(min(max(p_eff, 0.0), float(p)))


def _residual_ssr(ridge_model: RidgeCV, X_seed: np.ndarray, y_seed: np.ndarray) -> tuple[float, int]:
    resid = np.asarray(y_seed, dtype=float).reshape(-1) - np.asarray(
        ridge_model.predict(np.asarray(X_seed, dtype=float)), dtype=float
    ).reshape(-1)
    return float(np.sum(np.square(resid))), int(resid.size)


def _ridge_residual_variance(ridge_model: RidgeCV, X_seed: np.ndarray, y_seed: np.ndarray) -> tuple[float, float]:
    """
    Degrees-of-freedom-corrected seed residual variance.

    ``SSR / max(n - p_eff, 1)``, then floored at ``KALMAN_OBS_VARIANCE_FLOOR``.
    Returns ``(variance, p_eff)``.
    """
    ssr, n = _residual_ssr(ridge_model, X_seed, y_seed)
    p_eff = _ridge_effective_df(ridge_model, X_seed)
    var = ssr / max(n - p_eff, 1.0)
    return max(var, _obs_floor()), p_eff


def _baseline_betas(ridge_model: RidgeCV) -> np.ndarray:
    return np.insert(np.asarray(ridge_model.coef_, dtype=float), 0, float(ridge_model.intercept_))


def _as_scalar_variance(cov) -> float:
    arr = np.asarray(cov, dtype=float)
    if arr.size != 1:
        raise ValueError(f"EM observation covariance is not scalar, shape {arr.shape}")
    val = float(np.squeeze(arr))
    if not np.isfinite(val) or val < 0.0:
        raise ValueError(f"EM observation covariance is not a finite variance: {val}")
    return val


def _em_observation_variance(
    ridge_model: RidgeCV,
    X_seed: np.ndarray,
    y_seed: np.ndarray,
    transition_variance: float,
) -> float:
    """
    Fit observation covariance with pykalman EM on the seed window only.

    ``X_seed`` / ``y_seed`` are the Ridge seed (first ``KALMAN_SEED_MONTHS``).
    Callers pass history already cut at the as-of date, and this fit does not
    see months after that seed.
    """
    X = np.asarray(X_seed, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    y = np.asarray(y_seed, dtype=float).reshape(-1, 1)
    n = int(y.shape[0])
    baseline = _baseline_betas(ridge_model)
    n_dim_state = int(baseline.shape[0])
    if X.shape[0] != n:
        raise ValueError(
            f"EM seed window length mismatch: X has {X.shape[0]} rows, y has {n}"
        )
    X_with_const = np.hstack([np.ones((n, 1)), X])
    observation_matrices = X_with_const.reshape(n, 1, n_dim_state)
    init_var, _p_eff = _ridge_residual_variance(ridge_model, X, y.reshape(-1))
    kf = KalmanFilter(
        n_dim_obs=1,
        n_dim_state=n_dim_state,
        initial_state_mean=baseline,
        initial_state_covariance=np.eye(n_dim_state) * 0.1,
        transition_matrices=np.eye(n_dim_state),
        observation_matrices=observation_matrices,
        observation_covariance=np.array([[init_var]]),
        transition_covariance=np.eye(n_dim_state) * float(transition_variance),
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", module=r"pykalman(\.|$)")
        fitted = kf.em(
            y,
            n_iter=_EM_ITERATIONS,
            em_vars=["observation_covariance"],
        )
    return max(_as_scalar_variance(fitted.observation_covariance), _obs_floor())


def _observation_covariance(
    ridge_model: RidgeCV,
    X_seed: np.ndarray,
    y_seed: np.ndarray,
    transition_variance: float | None = None,
) -> float:
    """
    Observation noise for the Kalman measurement equation.

    - ``fixed``: legacy constant (``KALMAN_OBS_VARIANCE_FIXED``, historically 5.0).
    - ``ridge_residual``: ``SSR / max(n - p_eff, 1)`` on the seed window, floored.
    - ``em``: pykalman EM observation covariance on that same seed window, floored.
      A failed EM fit falls back to the ridge-residual variance.
    """
    mode = str(getattr(config, "KALMAN_OBS_VARIANCE_MODE", "ridge_residual")).lower()
    if mode == "fixed":
        return float(getattr(config, "KALMAN_OBS_VARIANCE_FIXED", 5.0))
    if mode == "ridge_residual":
        var, _p_eff = _ridge_residual_variance(ridge_model, X_seed, y_seed)
        return var
    if mode != "em":
        raise ValueError(
            f"Unknown KALMAN_OBS_VARIANCE_MODE={mode!r}; "
            "use 'ridge_residual', 'fixed', or 'em'."
        )
    if transition_variance is None:
        transition_variance = float(getattr(config, "KALMAN_TRANSITION_VARIANCE", 1e-5))
    try:
        return _em_observation_variance(
            ridge_model, X_seed, y_seed, transition_variance
        )
    except Exception as exc:  # noqa: BLE001 — one bad EM fit should not drop the name
        var, _p_eff = _ridge_residual_variance(ridge_model, X_seed, y_seed)
        print(
            "⚠️ Warning: EM observation variance failed on the seed window "
            f"({exc}). Using ridge residual variance {var:.6g}."
        )
        return var


def average_abs_beta_change(states: pd.DataFrame) -> float:
    """Mean absolute month-to-month change in factor betas (alpha excluded)."""
    beta_cols = [c for c in states.columns if str(c).startswith("beta_")]
    if len(states) < 2 or not beta_cols:
        return 0.0
    delta = states[beta_cols].diff().iloc[1:]
    return float(np.mean(np.abs(delta.to_numpy(dtype=float))))


def kalman_run_snapshot(profiles) -> dict | None:
    """One regression pass: per-ticker noise and average |Δβ|, plus cross-section means."""
    diag = getattr(profiles, "diagnostics", None)
    if not isinstance(diag, dict):
        return None
    per = diag.get("per_ticker") or {}
    if not per:
        return None
    noises = [float(row["obs_variance"]) for row in per.values()]
    changes = [float(row["avg_abs_beta_change"]) for row in per.values()]
    return {
        "obs_variance_mode": diag.get("obs_variance_mode"),
        "seed_months": diag.get("seed_months"),
        "n_tickers": len(per),
        "avg_obs_variance": float(np.mean(noises)),
        "avg_month_to_month_beta_change": float(np.mean(changes)),
        "per_ticker": per,
    }


def aggregate_kalman_snapshots(snapshots: list) -> dict | None:
    """Collapse per-rebalance Kalman snapshots for summary.json."""
    if not snapshots:
        return None
    noises = [float(s["avg_obs_variance"]) for s in snapshots]
    changes = [float(s["avg_month_to_month_beta_change"]) for s in snapshots]
    return {
        "obs_variance_mode": snapshots[-1].get("obs_variance_mode"),
        "seed_months": snapshots[-1].get("seed_months"),
        "n_rebalances": len(snapshots),
        "avg_obs_variance": float(np.mean(noises)),
        "avg_month_to_month_beta_change": float(np.mean(changes)),
        "per_rebalance": list(snapshots),
    }


def run_kalman_filter_regressions(etf_returns_df: pd.DataFrame, factor_df: pd.DataFrame) -> KalmanBetaProfiles:
    """
    Executes a Regularized Kalman Filter seeded by Ridge Regression
    to dynamically track ETF betas and alpha over time without collinearity collapse.
    """
    print("📈 Executing Regularized Kalman Filter (Ridge Seeded) for Dynamic Betas...")

    # Copy so we never mutate caller frames (walk-forward reuses hist_factors/macro).
    etf_returns_df = etf_returns_df.copy()
    factor_df = factor_df.copy()

    # Ensure exact index alignment safely, regardless of whether it's already a PeriodIndex
    if not isinstance(etf_returns_df.index, pd.PeriodIndex):
        etf_returns_df.index = pd.to_datetime(etf_returns_df.index).to_period("M")

    if not isinstance(factor_df.index, pd.PeriodIndex):
        factor_df.index = pd.to_datetime(factor_df.index).to_period("M")

    df_merged = etf_returns_df.join(factor_df, how="inner")
    results = {}
    per_ticker: dict[str, dict] = {}

    equity_factors = list(config.TARGET_FACTORS)
    transition_variance = float(getattr(config, "KALMAN_TRANSITION_VARIANCE", 1e-5))
    seed_months = _seed_months()
    mode = str(getattr(config, "KALMAN_OBS_VARIANCE_MODE", "ridge_residual")).lower()
    bond_fallback: list[str] = []

    for ticker in etf_returns_df.columns:
        requested = factors_for_ticker(ticker)
        factors = list(requested)
        # A fixed-income name stays on the equity factors until TERM and DEF
        # cover the Ridge seed. Dropping the name would make the switch look
        # like a universe change. FRED's corporate total-return window is short
        # enough that this matters.
        if factors != equity_factors:
            bond_cols = [ticker, "RF"] + factors
            bond_ready = all(c in df_merged.columns for c in bond_cols) and (
                len(df_merged[bond_cols].dropna()) >= seed_months
            )
            if not bond_ready:
                bond_fallback.append(str(ticker))
                factors = list(equity_factors)

        cols_to_keep = [ticker, "RF"] + factors

        # Verify ALL required columns survived the merge
        missing_cols = [c for c in cols_to_keep if c not in df_merged.columns]
        if missing_cols:
            continue

        df = df_merged[cols_to_keep].dropna().copy()

        # Seed Ridge and the noise estimate on the same opening window.
        if len(df) < seed_months:
            continue

        df["excess_ret"] = df[ticker] - df["RF"]

        # Extract matrices
        X = df[factors].values
        y = df["excess_ret"].values

        # --- 1. RIDGE REGRESSION BASELINE (Collinearity Fix) ---
        X_seed = X[:seed_months]
        y_seed = y[:seed_months]

        # RidgeCV automatically finds the best L2 penalty (alpha) to stabilize the betas
        ridge_model = RidgeCV(alphas=np.logspace(-4, 4, 100), fit_intercept=True).fit(
            X_seed, y_seed
        )

        # Combine the intercept (alpha) and the factor coefficients into our initial state vector
        baseline_betas = _baseline_betas(ridge_model)
        observation_cov = _observation_covariance(
            ridge_model,
            X_seed,
            y_seed,
            transition_variance=transition_variance,
        )
        if mode == "fixed":
            p_eff = None
        else:
            p_eff = _ridge_effective_df(ridge_model, X_seed)

        # --- 2. KALMAN FILTER ESTIMATION ---
        n_dim_state = len(factors) + 1  # intercept plus one beta per factor
        n_timesteps = len(y)
        state_columns = state_columns_for_factors(factors)

        # Create observation matrices with a constant for alpha: shape (n_timesteps, 1, n_dim_state)
        X_with_const = np.hstack([np.ones((n_timesteps, 1)), X])
        observation_matrices = X_with_const.reshape(n_timesteps, 1, n_dim_state)

        kf = KalmanFilter(
            n_dim_obs=1,
            n_dim_state=n_dim_state,
            initial_state_mean=baseline_betas,
            initial_state_covariance=np.eye(n_dim_state) * 0.1,
            transition_matrices=np.eye(n_dim_state),
            observation_matrices=observation_matrices,
            observation_covariance=observation_cov,
            transition_covariance=np.eye(n_dim_state) * transition_variance,
        )

        try:
            # Filter the hidden state sequences (Dynamic Betas).
            # pykalman can emit benign numerical warnings on ill-conditioned
            # steps; keep them local instead of silencing the whole process.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    module=r"pykalman(\.|$)",
                )
                state_means, _ = kf.filter(y)

            kalman_states = pd.DataFrame(
                state_means,
                index=df.index,
                columns=state_columns,
            )
            kalman_states.attrs["factors"] = list(factors)

            results[ticker] = kalman_states
            per_ticker[str(ticker)] = {
                "obs_variance": float(observation_cov),
                "avg_abs_beta_change": average_abs_beta_change(kalman_states),
                "p_eff": None if p_eff is None else float(p_eff),
                "n_obs": int(seed_months),
                "factor_set": "bond" if factors != equity_factors else "equity",
                "factors": list(factors),
            }
        except Exception as e:
            print(f"⚠️ Warning: Could not converge Kalman Filter for {ticker} ({e}).")

    if bond_fallback:
        preview = ", ".join(bond_fallback[:8])
        extra = "" if len(bond_fallback) <= 8 else f" (+{len(bond_fallback) - 8} more)"
        print(
            f"   Fixed-income factor set needs {seed_months} complete TERM/DEF months; "
            f"{len(bond_fallback)} names stay on the six equity factors: {preview}{extra}"
        )

    if per_ticker:
        noises = [row["obs_variance"] for row in per_ticker.values()]
        changes = [row["avg_abs_beta_change"] for row in per_ticker.values()]
        n_bond = sum(1 for row in per_ticker.values() if row.get("factor_set") == "bond")
        print(
            f"   Kalman noise ({mode}, seed={seed_months}m): "
            f"n={len(per_ticker)} bond_factor_set={n_bond} "
            f"avg_obs_var={float(np.mean(noises)):.6g} "
            f"avg_|d_beta|={float(np.mean(changes)):.6g}"
        )

    return KalmanBetaProfiles(
        results,
        diagnostics={
            "obs_variance_mode": mode,
            "seed_months": int(seed_months),
            "per_ticker": per_ticker,
        },
    )
