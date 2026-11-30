"""Tests for Ridge-seeded Kalman dynamic betas (obs variance modes)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from pykalman import KalmanFilter
from sklearn.linear_model import RidgeCV

import config
from modules.dynamic_beta_estimator import (
    _observation_covariance,
    _ridge_effective_df,
    aggregate_kalman_snapshots,
    average_abs_beta_change,
    kalman_run_snapshot,
    run_kalman_filter_regressions,
)
from run_walkforward_backtest import _write_period_artifacts


FACTORS = list(config.TARGET_FACTORS)


def _synthetic_step_beta_panel(
    n_months: int = 72,
    seed: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    One ETF whose true market beta steps 0.8 → 1.4 at the midpoint.

    Other factor loadings stay near zero; idiosyncratic noise is small so a
    well-tuned observation variance can track the step.
    """
    rng = np.random.default_rng(seed)
    idx = pd.period_range("2018-01", periods=n_months, freq="M")
    half = n_months // 2

    mkt = rng.normal(0.01, 0.04, size=n_months)
    factors = {f: rng.normal(0.0, 0.02, size=n_months) for f in FACTORS}
    factors["Mkt_RF"] = mkt
    rf = np.full(n_months, 0.002)

    beta_mkt = np.concatenate(
        [np.full(half, 0.8), np.full(n_months - half, 1.4)]
    )
    noise = rng.normal(0.0, 0.005, size=n_months)
    excess = 0.001 + beta_mkt * mkt + noise
    etf = excess + rf

    etf_df = pd.DataFrame({"SYNTH": etf}, index=idx)
    factor_df = pd.DataFrame(factors, index=idx)
    factor_df["RF"] = rf
    return etf_df, factor_df


def _legacy_hardcoded_kalman(
    etf_returns_df: pd.DataFrame, factor_df: pd.DataFrame
) -> pd.DataFrame:
    """Mirror pre-config behavior: observation_cov=5.0, transition_variance=1e-5."""
    df_merged = etf_returns_df.join(factor_df, how="inner")
    ticker = etf_returns_df.columns[0]
    df = df_merged[[ticker, "RF"] + FACTORS].dropna().copy()
    df["excess_ret"] = df[ticker] - df["RF"]
    X = df[FACTORS].values
    y = df["excess_ret"].values
    ridge = RidgeCV(alphas=np.logspace(-4, 4, 100), fit_intercept=True).fit(X[:12], y[:12])
    baseline = np.insert(ridge.coef_, 0, ridge.intercept_)
    n_dim = len(FACTORS) + 1
    X_with_const = np.hstack([np.ones((len(y), 1)), X]).reshape(len(y), 1, n_dim)
    kf = KalmanFilter(
        n_dim_obs=1,
        n_dim_state=n_dim,
        initial_state_mean=baseline,
        initial_state_covariance=np.eye(n_dim) * 0.1,
        transition_matrices=np.eye(n_dim),
        observation_matrices=X_with_const,
        observation_covariance=5.0,
        transition_covariance=np.eye(n_dim) * 0.00001,
    )
    state_means, _ = kf.filter(y)
    return pd.DataFrame(
        state_means,
        index=df.index,
        columns=[
            "alpha",
            "beta_mkt",
            "beta_smb",
            "beta_hml",
            "beta_rmw",
            "beta_cma",
            "beta_wml",
        ],
    )


def _df_adjusted_variance(ridge: RidgeCV, X: np.ndarray, y: np.ndarray, floor: float = 1e-6):
    """Independent SSR / (n - tr(H)) calculation, plus the old in-sample MSE."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    resid = y - np.asarray(ridge.predict(X), dtype=float).reshape(-1)
    ssr = float(np.sum(np.square(resid)))
    n, k = X.shape
    alpha = float(np.asarray(ridge.alpha_, dtype=float).reshape(-1)[0])
    Xc = X - X.mean(axis=0, keepdims=True)
    gram = Xc.T @ Xc
    slopes = np.linalg.solve(gram + alpha * np.eye(k), gram)
    p_eff = 1.0 + float(np.trace(slopes))
    adjusted = max(ssr / max(n - p_eff, 1.0), floor)
    uncorrected = max(ssr / n, floor)
    return adjusted, uncorrected, p_eff


def test_default_kalman_noise_settings():
    assert config.KALMAN_OBS_VARIANCE_MODE == "ridge_residual"
    assert config.KALMAN_SEED_MONTHS == 24
    assert config.KALMAN_OBS_VARIANCE_FLOOR == 1e-6


def test_observation_covariance_modes(monkeypatch):
    ridge = RidgeCV(alphas=[1.0], fit_intercept=True).fit(
        np.array([[1.0], [2.0], [3.0]]), np.array([1.0, 2.0, 3.1])
    )
    X = np.array([[1.0], [2.0], [3.0]])
    y = np.array([1.0, 2.0, 3.1])

    monkeypatch.setattr(config, "KALMAN_OBS_VARIANCE_MODE", "fixed")
    monkeypatch.setattr(config, "KALMAN_OBS_VARIANCE_FIXED", 5.0)
    assert _observation_covariance(ridge, X, y) == 5.0

    monkeypatch.setattr(config, "KALMAN_OBS_VARIANCE_MODE", "ridge_residual")
    monkeypatch.setattr(config, "KALMAN_OBS_VARIANCE_FLOOR", 1e-6)
    expected, uncorrected, _p_eff = _df_adjusted_variance(ridge, X, y, floor=1e-6)
    got = _observation_covariance(ridge, X, y)
    assert abs(got - expected) < 1e-12
    # In-sample MSE understates noise; the df correction moves it up.
    assert got > uncorrected


def test_ridge_residual_floor(monkeypatch):
    X = np.arange(1, 40, dtype=float).reshape(-1, 1)
    y = 1.5 + 0.25 * X[:, 0]
    ridge = RidgeCV(alphas=[1e-8], fit_intercept=True).fit(X, y)
    monkeypatch.setattr(config, "KALMAN_OBS_VARIANCE_MODE", "ridge_residual")
    monkeypatch.setattr(config, "KALMAN_OBS_VARIANCE_FLOOR", 0.5)
    assert _observation_covariance(ridge, X, y) == 0.5


def test_p_eff_fallback_uses_full_parameter_count(monkeypatch):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(30, 6))
    y = rng.normal(size=30)
    ridge = RidgeCV(alphas=[0.1], fit_intercept=True).fit(X, y)
    monkeypatch.setattr(config, "KALMAN_OBS_VARIANCE_MODE", "ridge_residual")
    monkeypatch.setattr(config, "KALMAN_OBS_VARIANCE_FLOOR", 0.0)

    def _boom(*_args, **_kwargs):
        raise np.linalg.LinAlgError("singular")

    monkeypatch.setattr(np.linalg, "solve", _boom)
    # p = 7 (intercept + six factors) when the hat-matrix trace cannot be formed.
    assert _ridge_effective_df(ridge, X) == 7.0
    resid = y - ridge.predict(X)
    ssr = float(np.sum(np.square(resid)))
    expected = ssr / (30 - 7)
    assert abs(_observation_covariance(ridge, X, y) - expected) < 1e-12


def test_df_adjusted_noise_within_25_percent_of_truth(monkeypatch):
    rng = np.random.default_rng(21)
    n = 800
    k = 6
    sigma = 0.02
    truth = sigma ** 2
    X = rng.normal(0.0, 0.05, size=(n, k))
    beta = np.array([1.1, 0.3, -0.2, 0.15, 0.05, -0.1])
    y = 0.002 + X @ beta + rng.normal(0.0, sigma, size=n)
    ridge = RidgeCV(alphas=np.logspace(-6, 2, 40), fit_intercept=True).fit(X, y)
    monkeypatch.setattr(config, "KALMAN_OBS_VARIANCE_MODE", "ridge_residual")
    monkeypatch.setattr(config, "KALMAN_OBS_VARIANCE_FLOOR", 1e-12)
    est = _observation_covariance(ridge, X, y)
    assert abs(est - truth) / truth < 0.25, f"estimate {est} vs truth {truth}"
    _adjusted, uncorrected, p_eff = _df_adjusted_variance(ridge, X, y, floor=1e-12)
    assert 1.0 < p_eff <= 7.0
    assert abs(est - truth) < abs(uncorrected - truth)


def test_fixed_mode_matches_legacy_hardcoded(monkeypatch):
    etf_df, factor_df = _synthetic_step_beta_panel()
    monkeypatch.setattr(config, "KALMAN_OBS_VARIANCE_MODE", "fixed")
    monkeypatch.setattr(config, "KALMAN_OBS_VARIANCE_FIXED", 5.0)
    monkeypatch.setattr(config, "KALMAN_TRANSITION_VARIANCE", 1e-5)
    # Legacy filter seeded on the first 12 months. The new default seed is 24.
    monkeypatch.setattr(config, "KALMAN_SEED_MONTHS", 12)

    got = run_kalman_filter_regressions(etf_df, factor_df)["SYNTH"]
    legacy = _legacy_hardcoded_kalman(etf_df, factor_df)
    pd.testing.assert_frame_equal(got, legacy, rtol=1e-10, atol=1e-10)


def test_ridge_residual_tracks_beta_step(monkeypatch):
    etf_df, factor_df = _synthetic_step_beta_panel()
    monkeypatch.setattr(config, "KALMAN_OBS_VARIANCE_MODE", "ridge_residual")
    monkeypatch.setattr(config, "KALMAN_TRANSITION_VARIANCE", 1e-5)
    monkeypatch.setattr(config, "KALMAN_OBS_VARIANCE_FLOOR", 1e-6)
    monkeypatch.setattr(config, "KALMAN_SEED_MONTHS", 24)

    states = run_kalman_filter_regressions(etf_df, factor_df)["SYNTH"]
    final_beta = float(states["beta_mkt"].iloc[-1])
    assert final_beta > 1.1, f"expected Kalman to track step toward 1.4; got {final_beta}"


def test_seed_months_skips_short_history_and_replaces_hardcoded_12(monkeypatch):
    etf_df, factor_df = _synthetic_step_beta_panel(n_months=18)
    monkeypatch.setattr(config, "KALMAN_OBS_VARIANCE_MODE", "ridge_residual")
    monkeypatch.setattr(config, "KALMAN_SEED_MONTHS", 24)
    assert run_kalman_filter_regressions(etf_df, factor_df) == {}

    monkeypatch.setattr(config, "KALMAN_SEED_MONTHS", 12)
    got = run_kalman_filter_regressions(etf_df, factor_df)
    assert "SYNTH" in got
    assert got.diagnostics["per_ticker"]["SYNTH"]["n_obs"] == 12


def _uncorrected_mse(ridge, X_seed, y_seed, transition_variance=None):
    del transition_variance
    resid = np.asarray(y_seed, dtype=float).reshape(-1) - np.asarray(
        ridge.predict(np.asarray(X_seed, dtype=float)), dtype=float
    ).reshape(-1)
    return max(float(np.mean(np.square(resid))), 1e-12)


def test_df_adjusted_betas_are_smoother_than_uncorrected(monkeypatch):
    etf_df, factor_df = _synthetic_step_beta_panel(n_months=96, seed=11)
    # Larger idiosyncratic noise so observation variance actually moves the gain.
    rng = np.random.default_rng(11)
    idx = etf_df.index
    extra = rng.normal(0.0, 0.02, size=len(idx))
    etf_df = etf_df.copy()
    etf_df["SYNTH"] = etf_df["SYNTH"] + extra

    monkeypatch.setattr(config, "KALMAN_TRANSITION_VARIANCE", 1e-4)
    monkeypatch.setattr(config, "KALMAN_OBS_VARIANCE_FLOOR", 1e-12)
    monkeypatch.setattr(config, "KALMAN_SEED_MONTHS", 24)
    monkeypatch.setattr(config, "KALMAN_OBS_VARIANCE_MODE", "ridge_residual")

    adjusted = run_kalman_filter_regressions(etf_df, factor_df)["SYNTH"]
    import modules.dynamic_beta_estimator as dbe

    monkeypatch.setattr(dbe, "_observation_covariance", _uncorrected_mse)
    raw = run_kalman_filter_regressions(etf_df, factor_df)["SYNTH"]

    adjusted_change = average_abs_beta_change(adjusted)
    raw_change = average_abs_beta_change(raw)
    assert adjusted_change < raw_change, (
        f"df-adjusted |Δβ| {adjusted_change} should be smoother than uncorrected {raw_change}"
    )


def test_em_mode_fits_seed_window_only(monkeypatch):
    etf_df, factor_df = _synthetic_step_beta_panel(n_months=72)
    monkeypatch.setattr(config, "KALMAN_OBS_VARIANCE_MODE", "em")
    monkeypatch.setattr(config, "KALMAN_SEED_MONTHS", 24)
    monkeypatch.setattr(config, "KALMAN_TRANSITION_VARIANCE", 1e-5)
    monkeypatch.setattr(config, "KALMAN_OBS_VARIANCE_FLOOR", 1e-8)

    import modules.dynamic_beta_estimator as dbe

    seen: list[dict] = []
    real_em = dbe.KalmanFilter.em

    def _wrapped(self, X, y=None, n_iter=10, em_vars=None):
        seen.append(
            {
                "n": int(np.asarray(X).shape[0]),
                "em_vars": list(em_vars) if em_vars is not None else None,
            }
        )
        return real_em(self, X, y=y, n_iter=2, em_vars=em_vars)

    monkeypatch.setattr(dbe.KalmanFilter, "em", _wrapped)
    profiles = run_kalman_filter_regressions(etf_df, factor_df)
    assert "SYNTH" in profiles
    assert seen, "em() was not called"
    assert all(row["n"] == 24 for row in seen)
    assert all(row["n"] < 72 for row in seen)
    assert all(row["em_vars"] == ["observation_covariance"] for row in seen)
    noise = profiles.diagnostics["per_ticker"]["SYNTH"]["obs_variance"]
    assert noise >= config.KALMAN_OBS_VARIANCE_FLOOR
    assert np.isfinite(noise)


def test_summary_logs_per_ticker_noise_and_beta_change(tmp_path, monkeypatch):
    etf_df, factor_df = _synthetic_step_beta_panel(n_months=36)
    monkeypatch.setattr(config, "KALMAN_OBS_VARIANCE_MODE", "ridge_residual")
    monkeypatch.setattr(config, "KALMAN_SEED_MONTHS", 24)
    monkeypatch.setattr(config, "KALMAN_OBS_VARIANCE_FLOOR", 1e-8)
    profiles = run_kalman_filter_regressions(etf_df, factor_df)
    snap = kalman_run_snapshot(profiles)
    ticker = snap["per_ticker"]["SYNTH"]
    assert ticker["obs_variance"] > 0
    assert ticker["avg_abs_beta_change"] >= 0
    assert snap["n_tickers"] == 1

    summary = aggregate_kalman_snapshots([{**snap, "rebalance_date": "2024-07"}])
    frame = pd.DataFrame({"Rebalance_Date": ["2024-07"]})
    frame.attrs["kalman"] = summary
    frame.attrs["start_date"] = "2024-07-31"
    frame.attrs["end_date"] = None
    frame.attrs["strategy_summary"] = {"sharpe": 0.1, "avg_turnover": 0.2}
    frame.attrs["benchmark_summaries"] = {}
    _write_period_artifacts(tmp_path, "HOLD_OUT", frame)
    payload = json.loads((tmp_path / "HOLD_OUT" / "summary.json").read_text())
    logged = payload["kalman"]["per_rebalance"][0]["per_ticker"]["SYNTH"]
    assert logged["obs_variance"] == pytest.approx(ticker["obs_variance"])
    assert logged["avg_abs_beta_change"] == pytest.approx(ticker["avg_abs_beta_change"])
    assert payload["kalman"]["avg_obs_variance"] == pytest.approx(snap["avg_obs_variance"])
    assert payload["kalman"]["avg_month_to_month_beta_change"] == pytest.approx(
        snap["avg_month_to_month_beta_change"]
    )
