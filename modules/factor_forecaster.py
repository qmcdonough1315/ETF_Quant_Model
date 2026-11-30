import numpy as np
import pandas as pd
from sklearn.multioutput import MultiOutputRegressor
import lightgbm as lgb
import config


def _as_month_period_index(df: pd.DataFrame) -> pd.DataFrame:
    """Align factor/macro frames on monthly PeriodIndex without mutating callers."""
    out = df.copy()
    if isinstance(out.index, pd.PeriodIndex):
        return out
    out.index = pd.to_datetime(out.index).to_period("M")
    return out


def build_factor_features(
    factor_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    lookback_lags: int = 3,
) -> pd.DataFrame:
    """Causal feature matrix (may contain leading NaNs from lags)."""
    factor_df = _as_month_period_index(factor_df)
    macro_df = _as_month_period_index(macro_df)
    df_factors = factor_df[config.TARGET_FACTORS].copy()

    X_dict = {}
    for col in config.TARGET_FACTORS:
        for lag in range(1, lookback_lags + 1):
            X_dict[f"{col}_lag{lag}"] = df_factors[col].shift(lag)
        X_dict[f"{col}_roll3_mean"] = df_factors[col].shift(1).rolling(3).mean()

    X_factors = pd.DataFrame(X_dict, index=df_factors.index)

    macro_features = macro_df.copy()
    # Skip both interaction terms unless every input is present. A missing
    # vix or credit_spread must not raise KeyError.
    interaction_cols = (
        "cpi_inflation",
        "yield_curve_slope",
        "wti_oil",
        "usd_index",
        "vix",
        "credit_spread",
    )
    if all(k in macro_features.columns for k in interaction_cols):
        macro_features["stagflation_risk"] = (
            macro_features["cpi_inflation"] * macro_features["yield_curve_slope"]
        )
        macro_features["vix_x_credit_spread"] = (
            macro_features["vix"] * macro_features["credit_spread"]
        )

    macro_lagged = macro_features.shift(1)
    return X_factors.join(macro_lagged, how="inner")


def build_factor_targets(
    factor_df: pd.DataFrame,
    horizon: int | None = None,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """
    Forward compounded factor returns over `horizon` months.

    Uses shift(-h) for labels only. Trailing rows where the forward window is
    incomplete are NaN and must not be used as training targets.

    `columns` defaults to ``TARGET_FACTORS``. Passing TERM/DEF builds those
    labels only and does not change the equity feature matrix.
    """
    if horizon is None:
        horizon = config.FORECAST_HORIZON_MONTHS

    factor_df = _as_month_period_index(factor_df)
    names = list(config.TARGET_FACTORS if columns is None else columns)
    missing = [col for col in names if col not in factor_df.columns]
    if missing:
        raise KeyError(f"Factor columns missing: {missing}")
    df_factors = factor_df[names].copy()

    Y_dict = {}
    for col in names:
        comp_return = pd.Series(1.0, index=df_factors.index)
        for h in range(1, horizon + 1):
            comp_return *= 1 + df_factors[col].shift(-h)
        Y_dict[f"fwd{horizon}m_{col}"] = comp_return - 1

    return pd.DataFrame(Y_dict, index=df_factors.index)


def create_factor_features_and_targets(
    factor_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    lookback_lags: int = 3,
    horizon: int | None = None,
):
    """
    Build aligned feature/target frames without jointly dropna'ing.

    Training must use only rows where both X and Y are complete. Prediction must
    use the latest feature-complete row that was excluded from that fit
    (normally the decision month, where forward Y is incomplete).
    """
    if horizon is None:
        horizon = config.FORECAST_HORIZON_MONTHS

    X_full = build_factor_features(factor_df, macro_df, lookback_lags=lookback_lags)
    Y_full = build_factor_targets(factor_df, horizon=horizon)
    common = X_full.index.intersection(Y_full.index)
    return X_full.loc[common], Y_full.loc[common]


def select_train_predict_indices(
    X: pd.DataFrame,
    Y: pd.DataFrame,
) -> tuple[pd.Index, object]:
    """
    Choose training rows and a single OOS predict index.

    Prefer the latest row with complete features and incomplete targets (true
    decision-date row). If every feature-complete row also has complete Y
    (e.g. history already truncated), hold out the last complete row from fit
    and predict it — never fit and predict the same row.
    """
    if X.empty or Y.empty:
        raise ValueError("Empty feature/target frames for factor forecast.")

    feature_ok = X.notna().all(axis=1)
    target_ok = Y.notna().all(axis=1)
    train_mask = feature_ok & target_ok
    pred_mask = feature_ok & ~target_ok

    if pred_mask.any():
        pred_idx = X.index[pred_mask][-1]
        train_index = X.index[train_mask]
    elif train_mask.any():
        complete_idx = X.index[train_mask]
        if len(complete_idx) < 2:
            raise ValueError(
                "Need at least two complete feature/target rows to hold out an OOS predict row."
            )
        pred_idx = complete_idx[-1]
        train_index = complete_idx[:-1]
    else:
        raise ValueError("No complete feature rows available for factor forecast.")

    if len(train_index) == 0:
        raise ValueError("No training rows remain after excluding the predict row.")
    if pred_idx in train_index:
        raise RuntimeError("Predict row must not appear in the training index.")

    return train_index, pred_idx


def _historical_forward_mean(series: pd.Series, horizon: int | None = None) -> float:
    """Compound the in-sample average monthly return over `horizon` months.

    The caller passes a point-in-time factor frame, so this mean does not see
    months after the decision cutoff. It is only the fallback when the TERM/DEF
    model cannot be fit.
    """
    if horizon is None:
        horizon = int(config.FORECAST_HORIZON_MONTHS)
    monthly = pd.to_numeric(series, errors="coerce").dropna()
    if monthly.empty:
        return 0.0
    avg = float(monthly.mean())
    if not np.isfinite(avg):
        return 0.0
    return float((1.0 + avg) ** int(horizon) - 1.0)


def _forecast_named_factors(
    factor_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    columns: list[str],
) -> dict[str, float]:
    """Forecast `columns` from the equity-factor feature matrix.

    A separate model so the six equity forecasts are unchanged.
    """
    X_full = build_factor_features(factor_df, macro_df)
    Y_full = build_factor_targets(factor_df, columns=columns)
    common = X_full.index.intersection(Y_full.index)
    X = X_full.loc[common]
    Y = Y_full.loc[common]
    train_index, pred_idx = select_train_predict_indices(X, Y)
    model = MultiOutputRegressor(lgb.LGBMRegressor(**config.FACTOR_GBM_PARAMS))
    model.fit(X.loc[train_index], Y.loc[train_index])
    pred_vector = model.predict(X.loc[[pred_idx]])[0]
    return {factor: float(pred) for factor, pred in zip(columns, pred_vector)}


def generate_factor_forecasts(
    factor_df: pd.DataFrame,
    macro_df: pd.DataFrame,
):
    """
    Fit on rows with complete forward targets; predict the latest decision-date
    feature row that was excluded from that fit.
    """
    X, Y = create_factor_features_and_targets(
        factor_df, macro_df, horizon=config.FORECAST_HORIZON_MONTHS
    )
    train_index, pred_idx = select_train_predict_indices(X, Y)

    base_gbm = lgb.LGBMRegressor(**config.FACTOR_GBM_PARAMS)
    model = MultiOutputRegressor(base_gbm).fit(X.loc[train_index], Y.loc[train_index])

    pred_vector = model.predict(X.loc[[pred_idx]])[0]
    predictions = {
        factor: float(pred) for factor, pred in zip(config.TARGET_FACTORS, pred_vector)
    }
    # TERM and DEF are forecast only while the research switch is on, and only
    # from the same lagged equity/macro features. The equity fit above is not
    # refit, so those six predictions stay put.
    if bool(getattr(config, "FIXED_INCOME_FACTORS", False)):
        extra = [
            factor
            for factor in getattr(config, "BOND_FACTORS", [])
            if factor not in predictions and factor in factor_df.columns
        ]
        if extra:
            try:
                predictions.update(_forecast_named_factors(factor_df, macro_df, extra))
            except Exception as exc:  # noqa: BLE001 — equity forecasts already exist
                print(
                    f"⚠️ Bond-factor forecast failed ({exc}). "
                    "Using the in-sample average compounded over the horizon."
                )
                for factor in extra:
                    predictions[factor] = _historical_forward_mean(factor_df[factor])
    return {
        "predictions": predictions,
        "asof": str(pred_idx),
        "train_end": str(train_index[-1]),
        "n_train": int(len(train_index)),
    }
