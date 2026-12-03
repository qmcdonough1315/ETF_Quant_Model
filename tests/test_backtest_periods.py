"""Import-time guard: tune=True windows must end before HOLD_OUT starts.

Also covers the tune flag on resolve_period, the HOLD_OUT knob freeze, and
the fitting hook that refuses updates when tune is False.
"""

from __future__ import annotations

import copy
import json

import pandas as pd
import pytest

import config
from modules.research_knobs import (
    LOCK_NOTE,
    LOCKED_KNOBS_PATH,
    RESEARCH_KNOB_NAMES,
    ResearchKnobsFrozen,
    drifted_keys,
    fit_research_knobs,
    load_locked_knobs,
    prepare_knob_freeze,
    snapshot_research_knobs,
    write_locked_knobs,
)
from run_walkforward_backtest import (
    resolve_period,
    resolve_tune_flag,
    run_walkforward_backtest,
)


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


def test_resolve_period_tune_flag_and_windows_are_unchanged():
    hold_id, hold_start, hold_end, _hold_step, hold_tune = resolve_period(
        "HOLD_OUT", None, None, None
    )
    full_id, full_start, full_end, _full_step, full_tune = resolve_period(
        "FULL", None, None, None
    )
    assert hold_id == "HOLD_OUT"
    assert hold_start == "2024-07-31"
    assert hold_end is None
    assert hold_tune is False
    assert full_id == "FULL"
    assert full_start == "2019-01-31"
    assert full_end == "2024-06-30"
    assert full_tune is True
    assert resolve_tune_flag("HOLD_OUT", None) is False
    assert resolve_tune_flag("FULL", None) is True
    assert resolve_tune_flag("CUSTOM", None) is True
    # Development default stays FULL. Model defaults from the merged weekly
    # PRs stay put: ridge-residual Kalman noise, bond factors off.
    assert config.BACKTEST_DEFAULT_PERIOD == "FULL"
    assert config.KALMAN_OBS_VARIANCE_MODE == "ridge_residual"
    assert config.FIXED_INCOME_FACTORS is False


def test_committed_lockfile_matches_config_and_is_not_a_pre_hold_out_reconstruction():
    assert LOCKED_KNOBS_PATH.is_file()
    payload = json.loads(LOCKED_KNOBS_PATH.read_text(encoding="utf-8"))
    assert "2024-07-31" in payload["note"]
    assert "not a reconstruction" in payload["note"]
    assert payload["note"] == LOCK_NOTE
    locked = load_locked_knobs(LOCKED_KNOBS_PATH)
    assert list(locked) == list(RESEARCH_KNOB_NAMES)
    assert drifted_keys(snapshot_research_knobs(), locked) == []
    assert locked["KALMAN_OBS_VARIANCE_MODE"] == "ridge_residual"
    assert locked["FIXED_INCOME_FACTORS"] is False


def test_missing_lockfile_is_written_from_the_current_config(tmp_path):
    path = tmp_path / "locked_knobs.json"
    freeze = prepare_knob_freeze(
        tune=False,
        period_id="HOLD_OUT",
        lock_path=path,
    )
    assert path.is_file()
    assert freeze.lock_written is True
    assert freeze.tune is False
    assert freeze.headline_oos is True
    written = json.loads(path.read_text(encoding="utf-8"))
    assert "2024-07-31" in written["note"]
    assert "not a reconstruction" in written["note"]
    assert drifted_keys(snapshot_research_knobs(), written["knobs"]) == []
    assert freeze.frozen_knobs["ALPHA_SHRINKAGE_WEIGHT"] == pytest.approx(
        config.ALPHA_SHRINKAGE_WEIGHT
    )


def test_tune_false_refuses_when_config_drifts_from_the_lock(monkeypatch, tmp_path):
    path = tmp_path / "locked_knobs.json"
    write_locked_knobs(path)
    monkeypatch.setattr(config, "ALPHA_SHRINKAGE_WEIGHT", 0.10)
    with pytest.raises(SystemExit, match="ALPHA_SHRINKAGE_WEIGHT"):
        prepare_knob_freeze(tune=False, period_id="HOLD_OUT", lock_path=path)
    assert config.ALPHA_SHRINKAGE_WEIGHT == pytest.approx(0.10)


def test_allow_unlocked_knobs_records_drift_and_still_freezes(monkeypatch, tmp_path):
    path = tmp_path / "locked_knobs.json"
    write_locked_knobs(path)
    monkeypatch.setattr(config, "MAX_HOLDINGS", 4)
    freeze = prepare_knob_freeze(
        tune=False,
        period_id="HOLD_OUT",
        allow_unlocked_knobs=True,
        lock_path=path,
    )
    assert freeze.knob_lock_override is True
    assert freeze.knob_drift == ("MAX_HOLDINGS",)
    assert freeze.apply_knobs is None
    assert freeze.frozen_knobs["MAX_HOLDINGS"] == 4
    assert config.MAX_HOLDINGS == 4


def test_fit_research_knobs_is_a_noop_and_refuses_updates_when_tune_is_false():
    before_objects = {name: getattr(config, name) for name in RESEARCH_KNOB_NAMES}
    before = snapshot_research_knobs()
    returned = fit_research_knobs(False, None)
    assert drifted_keys(returned, before) == []
    assert config.FACTOR_TILTS is before_objects["FACTOR_TILTS"]

    same = fit_research_knobs(False, {"ALPHA_SHRINKAGE_WEIGHT": before["ALPHA_SHRINKAGE_WEIGHT"]})
    assert drifted_keys(same, before) == []
    assert config.ALPHA_SHRINKAGE_WEIGHT == before["ALPHA_SHRINKAGE_WEIGHT"]

    proposed = {"ALPHA_SHRINKAGE_WEIGHT": 0.10, "MAX_HOLDINGS": 3}
    with pytest.raises(ResearchKnobsFrozen, match="ALPHA_SHRINKAGE_WEIGHT"):
        fit_research_knobs(False, proposed)
    assert config.ALPHA_SHRINKAGE_WEIGHT == before["ALPHA_SHRINKAGE_WEIGHT"]
    assert config.MAX_HOLDINGS == before["MAX_HOLDINGS"]
    assert config.FACTOR_TILTS is before_objects["FACTOR_TILTS"]


def test_fit_research_knobs_applies_updates_only_when_tune_is_true():
    before_objects = {name: getattr(config, name) for name in RESEARCH_KNOB_NAMES}
    try:
        updated = fit_research_knobs(True, {"ALPHA_SHRINKAGE_WEIGHT": 0.10})
        assert updated["ALPHA_SHRINKAGE_WEIGHT"] == pytest.approx(0.10)
        assert config.ALPHA_SHRINKAGE_WEIGHT == pytest.approx(0.10)
        with pytest.raises(ValueError, match="Unknown research knobs"):
            fit_research_knobs(True, {"NOT_A_KNOB": 1})
    finally:
        for name, value in before_objects.items():
            setattr(config, name, value)
    assert config.ALPHA_SHRINKAGE_WEIGHT == pytest.approx(0.75)


def _offline_panel():
    dates = pd.to_datetime(["2020-01-31", "2020-02-29", "2020-03-31", "2020-04-30"])
    prices = pd.DataFrame(
        {
            "AAA": [0.0, 0.10, -0.25, 0.20],
            "VOO": [0.0, 0.01, 0.01, 0.01],
            "JEPI": [0.0, 0.01, 0.01, 0.01],
            "VGT": [0.0, 0.01, 0.01, 0.01],
        },
        index=dates,
    )
    factors = pd.DataFrame(
        {"Mkt-RF": [0.01, 0.01, 0.01, 0.01], "RF": [0.001, 0.001, 0.001, 0.001]},
        index=dates,
    )
    macro = pd.DataFrame({"vix": [15.0, 16.0, 17.0, 18.0]}, index=dates)
    return prices, factors, macro


def _patch_offline(monkeypatch, score):
    vintages = pd.DataFrame(
        {
            "series_id": ["CPIAUCSL"],
            "date": [pd.Timestamp("2019-12-01")],
            "realtime_start": [pd.Timestamp("2020-01-14")],
            "realtime_end": ["9999-12-31"],
            "value": [100.0],
        }
    )
    vintages.attrs["macro_vintage_source"] = "alfred_cache"
    monkeypatch.setattr(
        "run_walkforward_backtest.fetch_macro_vintages",
        lambda *_a, **_k: vintages,
    )
    monkeypatch.setattr(
        "run_walkforward_backtest.fetch_all_data",
        lambda *_a, **_k: _offline_panel(),
    )
    monkeypatch.setattr("run_walkforward_backtest.universe_asof", lambda *_a, **_k: ["AAA"])
    monkeypatch.setattr(
        "run_walkforward_backtest.run_kalman_filter_regressions",
        lambda *_a, **_k: {},
    )
    monkeypatch.setattr(
        "run_walkforward_backtest.generate_factor_forecasts",
        lambda *_a, **_k: {},
    )
    monkeypatch.setattr("run_walkforward_backtest.score_and_rank_funds", score)


def _run_offline(monkeypatch, tmp_path, *, period_id: str, tune=None, score=None, **kwargs):
    if score is None:
        def score(*_a, **_k):
            return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    _patch_offline(monkeypatch, score)
    return run_walkforward_backtest(
        start_date="2020-01-31",
        end_date="2020-04-30",
        initial_capital=10_000.0,
        rebalance_step_months=1,
        risk_free_rate=0.0,
        cost_bps_one_way=0.0,
        period_id=period_id,
        universe=["AAA"],
        fail_on_error=False,
        artifact_dir=tmp_path,
        tune=tune,
        exit_rule="calendar_3m",
        **kwargs,
    )


def test_hold_out_summary_records_tune_false_and_frozen_knobs(monkeypatch, tmp_path, capsys):
    tilts = config.FACTOR_TILTS
    results = _run_offline(monkeypatch, tmp_path, period_id="HOLD_OUT")
    assert results.attrs["tune"] is False
    assert results.attrs["headline_oos"] is True
    assert results.attrs["frozen_knobs"]["KALMAN_OBS_VARIANCE_MODE"] == "ridge_residual"
    assert results.attrs["frozen_knobs"]["FIXED_INCOME_FACTORS"] is False
    summary = json.loads((tmp_path / "HOLD_OUT" / "summary.json").read_text(encoding="utf-8"))
    assert summary["tune"] is False
    assert summary["headline_oos"] is True
    knobs = summary["frozen_knobs"]
    assert isinstance(knobs, dict)
    assert list(knobs) == list(RESEARCH_KNOB_NAMES)
    assert drifted_keys(knobs, snapshot_research_knobs()) == []
    assert summary["knob_lock"]["loaded"] is True
    assert summary["knob_lock"]["override"] is False
    printed = capsys.readouterr().out
    assert "WALK-FORWARD BACKTEST [HOLD_OUT] tune=False" in printed
    assert "out-of-sample report card" in printed
    assert "FULL is the pre-lock span" in printed
    assert "headline_oos=True" in printed
    assert "In-run fitting is refused" in printed
    # Binding the lock for the run restores the original tilt dict.
    assert config.FACTOR_TILTS is tilts


def test_full_summary_stays_tune_true_without_a_freeze(monkeypatch, tmp_path, capsys):
    results = _run_offline(monkeypatch, tmp_path, period_id="FULL")
    assert results.attrs["tune"] is True
    assert results.attrs["headline_oos"] is False
    assert results.attrs["frozen_knobs"] is None
    summary = json.loads((tmp_path / "FULL" / "summary.json").read_text(encoding="utf-8"))
    assert summary["tune"] is True
    assert summary["headline_oos"] is False
    assert summary["frozen_knobs"] is None
    printed = capsys.readouterr().out
    assert "WALK-FORWARD BACKTEST [FULL] tune=True" in printed
    assert "pre-lock development span" in printed
    assert "HOLD_OUT is the out-of-sample headline" in printed


def test_tune_false_summary_freezes_knobs_for_a_non_hold_out_period(monkeypatch, tmp_path):
    results = _run_offline(monkeypatch, tmp_path, period_id="COVID", tune=False)
    assert results.attrs["tune"] is False
    assert results.attrs["headline_oos"] is False
    summary = json.loads((tmp_path / "COVID" / "summary.json").read_text(encoding="utf-8"))
    assert summary["tune"] is False
    assert summary["headline_oos"] is False
    assert summary["frozen_knobs"]["FORECAST_HORIZON_MONTHS"] == config.FORECAST_HORIZON_MONTHS


def test_runner_refuses_hold_out_before_prices_when_knobs_drift(monkeypatch, tmp_path):
    fetched = {"n": 0}

    def _prices(*_a, **_k):
        fetched["n"] += 1
        raise AssertionError("prices were fetched after a knob-lock refusal")

    monkeypatch.setattr("run_walkforward_backtest.fetch_all_data", _prices)
    monkeypatch.setattr(config, "FIXED_INCOME_FACTORS", True)
    with pytest.raises(SystemExit, match="FIXED_INCOME_FACTORS"):
        run_walkforward_backtest(
            period_id="HOLD_OUT",
            start_date="2024-07-31",
            end_date=None,
            universe=["AAA"],
            artifact_dir=tmp_path,
        )
    assert fetched["n"] == 0
    assert config.FIXED_INCOME_FACTORS is True


def test_in_run_knob_mutation_on_tune_false_exits_and_restores(monkeypatch, tmp_path):
    def _score(*_a, **_k):
        config.ALPHA_SHRINKAGE_WEIGHT = 0.11
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    with pytest.raises(SystemExit, match="ALPHA_SHRINKAGE_WEIGHT"):
        _run_offline(monkeypatch, tmp_path, period_id="HOLD_OUT", score=_score)
    assert config.ALPHA_SHRINKAGE_WEIGHT == pytest.approx(0.75)


def test_fit_hook_inside_the_run_is_not_swallowed_when_tune_is_false(monkeypatch, tmp_path):
    def _score(*_a, **_k):
        fit_research_knobs(False, {"MAX_HOLDINGS": 3})
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    with pytest.raises(ResearchKnobsFrozen, match="MAX_HOLDINGS"):
        _run_offline(monkeypatch, tmp_path, period_id="HOLD_OUT", score=_score)
    assert config.MAX_HOLDINGS == 15
