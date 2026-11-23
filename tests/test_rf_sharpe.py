"""Ken French period RF and the walk-forward Sharpe helper."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from modules.walkforward_metrics import (
    average_ken_french_period_rf,
    calculate_sharpe_ratio,
    calculate_sharpe_ratio_from_period_rf,
    holding_window_rf_series,
)


def test_constant_period_rf_matches_flat_annual_sharpe():
    rets = pd.Series([0.05, 0.01, 0.04, -0.02])
    annual = 0.03
    periods_per_year = 4.0
    period = (1.0 + annual) ** (1.0 / periods_per_year) - 1.0
    got = calculate_sharpe_ratio_from_period_rf(
        rets, pd.Series([period] * len(rets)), periods_per_year
    )
    assert got == pytest.approx(calculate_sharpe_ratio(rets, annual, periods_per_year))


def test_varying_ken_french_rf_changes_sharpe():
    rets = pd.Series([0.05, 0.01, 0.04])
    period_rf = pd.Series([0.01, 0.02, 0.005])
    excess = rets - period_rf
    expected = float(excess.mean() / excess.std() * np.sqrt(4.0))
    got = calculate_sharpe_ratio_from_period_rf(rets, period_rf, 4.0)
    flat = calculate_sharpe_ratio(rets, 0.03, 4.0)
    assert got == pytest.approx(expected)
    assert got != pytest.approx(flat)


def test_nan_return_is_dropped_before_excess_sharpe():
    rets = pd.Series([0.05, float("nan"), 0.01])
    period_rf = pd.Series([0.01, 0.02, 0.005])
    got = calculate_sharpe_ratio_from_period_rf(rets, period_rf, 4.0)
    kept = calculate_sharpe_ratio_from_period_rf(
        pd.Series([0.05, 0.01]), pd.Series([0.01, 0.005]), 4.0
    )
    assert got == pytest.approx(kept)


def test_zero_excess_vol_and_empty_series_are_zero():
    assert calculate_sharpe_ratio_from_period_rf(pd.Series(dtype=float), 0.01, 4.0) == 0.0
    assert (
        calculate_sharpe_ratio_from_period_rf(pd.Series([0.02, 0.02]), pd.Series([0.01, 0.01]), 4.0)
        == 0.0
    )


def test_average_ken_french_rf_compounds_window_mean_or_falls_back():
    idx = pd.period_range("2020-01", periods=4, freq="M")
    rf = pd.Series([0.001, 0.002, 0.003, 0.004], index=idx)
    value, source = average_ken_french_period_rf(
        rf, "2020-01", "2020-03", fallback_annual=0.03, periods_per_year=4.0
    )
    assert source == "ken_french"
    assert value == pytest.approx((1.0 + 0.002) ** 3 - 1.0)

    # Timestamp index, same months the walk-forward frame uses.
    stamped = pd.Series(
        [0.001, 0.002, 0.003],
        index=pd.to_datetime(["2020-01-31", "2020-02-29", "2020-03-31"]),
    )
    stamped_value, stamped_source = average_ken_french_period_rf(
        stamped, "2020-01", "2020-03", fallback_annual=0.03, periods_per_year=4.0
    )
    assert stamped_source == "ken_french"
    assert stamped_value == pytest.approx(value)

    missing, missing_source = average_ken_french_period_rf(
        rf, "2018-01", "2018-03", fallback_annual=0.03, periods_per_year=4.0
    )
    assert missing_source == "flat_fallback"
    assert missing == pytest.approx((1.03) ** 0.25 - 1.0)

    none_value, none_source = average_ken_french_period_rf(
        None, "2020-01", "2020-03", fallback_annual=0.0, periods_per_year=4.0
    )
    assert none_source == "flat_fallback"
    assert none_value == pytest.approx(0.0)


def test_holding_window_series_labels_mixed_coverage():
    rf = pd.Series(
        [0.002, 0.002, 0.002],
        index=pd.period_range("2020-02", periods=3, freq="M"),
    )
    starts = pd.Series(["2020-02", "2019-01"])
    ends = pd.Series(["2020-04", "2019-03"])
    series, label = holding_window_rf_series(
        starts, ends, rf, fallback_annual=0.03, periods_per_year=4.0
    )
    assert label == "mixed"
    assert series.iloc[0] == pytest.approx((1.002) ** 3 - 1.0)
    assert series.iloc[1] == pytest.approx((1.03) ** 0.25 - 1.0)
