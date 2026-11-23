"""Import-time guard: tune=True windows must end before HOLD_OUT starts."""

from __future__ import annotations

import copy

import pytest

import config


def test_live_tune_periods_end_before_hold_out():
    config.assert_tune_periods_precede_hold_out()
    hold_start = config.BACKTEST_PERIODS["HOLD_OUT"]["start"]
    assert hold_start == "2024-07-31"
    assert config.BACKTEST_PERIODS["HOLD_OUT"]["tune"] is False
    assert config.BACKTEST_PERIODS["FULL"]["end"] == "2024-06-30"
    assert config.BACKTEST_PERIODS["FULL"]["tune"] is True
    assert config.BACKTEST_PERIODS["THEME_3_6"]["end"] == "2024-06-30"
    for key, spec in config.BACKTEST_PERIODS.items():
        if not spec.get("tune", False):
            continue
        assert spec.get("end"), key
        assert spec["end"] < hold_start


def test_tune_period_that_covers_hold_out_fails():
    periods = copy.deepcopy(config.BACKTEST_PERIODS)
    periods["FULL"]["end"] = "2025-12-31"
    with pytest.raises(AssertionError, match="FULL"):
        config.assert_tune_periods_precede_hold_out(periods)


def test_tune_period_ending_on_hold_out_start_fails():
    periods = copy.deepcopy(config.BACKTEST_PERIODS)
    periods["BULL_23_24"]["end"] = periods["HOLD_OUT"]["start"]
    with pytest.raises(AssertionError, match="BULL_23_24"):
        config.assert_tune_periods_precede_hold_out(periods)


def test_open_ended_tune_period_fails():
    periods = copy.deepcopy(config.BACKTEST_PERIODS)
    periods["THEME_3_6"]["end"] = None
    with pytest.raises(AssertionError, match="THEME_3_6"):
        config.assert_tune_periods_precede_hold_out(periods)


def test_hold_out_itself_may_stay_open():
    periods = copy.deepcopy(config.BACKTEST_PERIODS)
    periods["HOLD_OUT"]["end"] = None
    periods["HOLD_OUT"]["tune"] = False
    config.assert_tune_periods_precede_hold_out(periods)
