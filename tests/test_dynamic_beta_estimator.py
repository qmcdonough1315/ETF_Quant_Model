"""Tests for Ridge-seeded Kalman dynamic betas (obs variance modes)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pykalman import KalmanFilter
from sklearn.linear_model import RidgeCV

import config
from modules.dynamic_beta_estimator import (
    _observation_covariance,
    run_kalman_filter_regressions,
)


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
    resid = y - ridge.predict(X)
    expected = max(float(np.mean(np.square(resid))), 1e-6)
    assert abs(_observation_covariance(ridge, X, y) - expected) < 1e-12


def test_fixed_mode_matches_legacy_hardcoded(monkeypatch):
    etf_df, factor_df = _synthetic_step_beta_panel()
    monkeypatch.setattr(config, "KALMAN_OBS_VARIANCE_MODE", "fixed")
    monkeypatch.setattr(config, "KALMAN_OBS_VARIANCE_FIXED", 5.0)
    monkeypatch.setattr(config, "KALMAN_TRANSITION_VARIANCE", 1e-5)

    got = run_kalman_filter_regressions(etf_df, factor_df)["SYNTH"]
    legacy = _legacy_hardcoded_kalman(etf_df, factor_df)
    pd.testing.assert_frame_equal(got, legacy, rtol=1e-10, atol=1e-10)


def test_ridge_residual_tracks_beta_step(monkeypatch):
    etf_df, factor_df = _synthetic_step_beta_panel()
    monkeypatch.setattr(config, "KALMAN_OBS_VARIANCE_MODE", "ridge_residual")
    monkeypatch.setattr(config, "KALMAN_TRANSITION_VARIANCE", 1e-5)
    monkeypatch.setattr(config, "KALMAN_OBS_VARIANCE_FLOOR", 1e-6)

    states = run_kalman_filter_regressions(etf_df, factor_df)["SYNTH"]
    final_beta = float(states["beta_mkt"].iloc[-1])
    assert final_beta > 1.1, f"expected Kalman to track step toward 1.4; got {final_beta}"
