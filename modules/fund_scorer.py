import pandas as pd
import numpy as np
import config
from modules.portfolio_optimizer import attach_horizon_volatility, construct_portfolio


def _factor_set(states: pd.DataFrame) -> list[str]:
    """Infer the regressors from the Kalman columns.

    A bond profile has TERM and DEF betas and not the equity-only betas.
    Anything else, including a fixed-income name that fell back because the
    bond sample was shorter than the seed, is the six-factor set.
    """
    columns = set(states.columns)
    bond = list(getattr(config, "BOND_FACTORS", ["Mkt_RF", "TERM", "DEF"]))
    bond_cols = {config.FACTOR_STATE_COLUMNS[f] for f in bond}
    equity_only = {
        config.FACTOR_STATE_COLUMNS[f]
        for f in config.TARGET_FACTORS
        if f not in bond
    }
    if bond_cols.issubset(columns) and not (equity_only & columns):
        return bond
    return list(config.TARGET_FACTORS)


def _state_value(recent: pd.Series, factor: str, *, required: bool) -> float:
    column = config.FACTOR_STATE_COLUMNS[factor]
    if column not in recent.index or pd.isna(recent[column]):
        if required:
            raise KeyError(f"{factor} beta column {column} is missing")
        # Not estimated on this factor set. Zero keeps the RMW screen and the
        # HML/CMA tilt from treating a missing loading as a drag.
        return 0.0
    return float(recent[column])


def _tilted_prediction(factor: str, factor_preds: dict) -> float:
    if factor not in factor_preds:
        raise KeyError(
            f"No forecast for {factor}. Fixed-income scoring needs Mkt_RF, TERM, "
            "and DEF predictions when that name was fit on BOND_FACTORS."
        )
    tilt = float(config.FACTOR_TILTS.get(factor, 1.0))
    return float(factor_preds[factor]) * tilt


def score_and_rank_funds(
    beta_profiles: dict,
    forecast_report: dict,
    prices: pd.DataFrame,
    max_holdings: int = None,
    restricted_tickers: list = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    if restricted_tickers is None:
        restricted_tickers = []

    factor_preds = forecast_report["predictions"]
    horizon = config.FORECAST_HORIZON_MONTHS
    include_bond_columns = bool(getattr(config, "FIXED_INCOME_FACTORS", False)) or any(
        _factor_set(df) != list(config.TARGET_FACTORS) for df in beta_profiles.values()
    )

    scoring_data = []

    for ticker, df in beta_profiles.items():
        # STRICT WASH-SALE ENFORCEMENT: Skip if recently harvested for a loss
        if ticker in restricted_tickers:
            continue

        if len(df) < config.FUND_SCORE_EWM_TAIL_MONTHS:
            continue

        recent_states = (
            df.tail(config.FUND_SCORE_EWM_TAIL_MONTHS)
            .ewm(span=config.FUND_SCORE_EWM_SPAN)
            .mean()
            .iloc[-1]
        )

        factors = _factor_set(df)
        beta_vector = np.array(
            [_state_value(recent_states, factor, required=True) for factor in factors]
        )
        predicted_vector = np.array(
            [_tilted_prediction(factor, factor_preds) for factor in factors]
        )
        expected_factor_return = float(np.dot(beta_vector, predicted_vector))

        # Kalman alpha is a monthly intercept; compound to the forecast horizon
        alpha_horizon = ((1 + recent_states["alpha"]) ** horizon) - 1

        row = {
            "Ticker": ticker,
            "Expected_Factor_Return_3M": expected_factor_return,
            "Raw_Alpha_3M": alpha_horizon,
        }
        for factor in config.TARGET_FACTORS:
            row[config.FACTOR_SCORE_COLUMNS[factor]] = _state_value(
                recent_states, factor, required=factor in factors
            )
        if include_bond_columns:
            for factor in config.BOND_FACTORS:
                if factor in config.TARGET_FACTORS:
                    continue
                row[config.FACTOR_SCORE_COLUMNS[factor]] = _state_value(
                    recent_states, factor, required=factor in factors
                )
            row["Factor_Set"] = "bond" if factors == list(config.BOND_FACTORS) else "equity"
        scoring_data.append(row)

    scores_df = pd.DataFrame(scoring_data)
    if scores_df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    # Shrinkage & Total Expected Return
    mean_alpha = scores_df["Raw_Alpha_3M"].mean()
    w = config.ALPHA_SHRINKAGE_WEIGHT
    scores_df["Shrunk_Alpha_3M"] = (w * scores_df["Raw_Alpha_3M"]) + ((1 - w) * mean_alpha)
    scores_df["Total_Expected_Return_3M"] = (
        scores_df["Expected_Factor_Return_3M"] + scores_df["Shrunk_Alpha_3M"]
    )

    scores_df = attach_horizon_volatility(scores_df, prices)
    if scores_df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    top_picks = construct_portfolio(
        scores_df=scores_df,
        prices=prices,
        factor_preds=factor_preds,
        max_holdings=max_holdings,
    )
    if top_picks.empty:
        return pd.DataFrame(), pd.DataFrame(), scores_df

    beta_cols = ["Ticker"] + [
        config.FACTOR_SCORE_COLUMNS[factor] for factor in config.TARGET_FACTORS
    ]
    for factor in getattr(config, "BOND_FACTORS", []):
        column = config.FACTOR_SCORE_COLUMNS.get(factor)
        if column and column in top_picks.columns and column not in beta_cols:
            beta_cols.append(column)
    if "Factor_Set" in top_picks.columns:
        beta_cols.append("Factor_Set")
    top_betas_df = top_picks[beta_cols].copy()

    # Full scored universe (pre-MVO) for options-sleeve composites / analytics.
    return top_picks, top_betas_df, scores_df
