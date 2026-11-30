"""--no-tilts flattens FACTOR_TILTS for one run. The default path still reads config."""

from __future__ import annotations

import json
import sys

import pandas as pd
import pytest

import config
from modules.fund_scorer import score_and_rank_funds
from run_walkforward_backtest import (
    _apply_run_factor_tilts,
    main,
    resolve_factor_tilts,
)

# Production defaults. --no-tilts must not edit this dict.
# TERM and DEF stay at 1.0; they are recorded and unused while
# FIXED_INCOME_FACTORS is False.
_CONFIGURED_TILTS = {
    "Mkt_RF": 1.0,
    "SMB": 1.0,
    "HML": 1.5,
    "RMW": 1.0,
    "CMA": 1.5,
    "WML": 1.25,
    "TERM": 1.0,
    "DEF": 1.0,
}


def _assert_tilt_map(actual: dict, expected: dict) -> None:
    assert set(actual) == set(expected)
    for key, value in expected.items():
        assert actual[key] == pytest.approx(float(value))


def test_config_factor_tilts_defaults_are_unchanged() -> None:
    _assert_tilt_map(dict(config.FACTOR_TILTS), _CONFIGURED_TILTS)


def test_resolve_no_tilts_is_flat_and_default_reads_config(monkeypatch) -> None:
    original = config.FACTOR_TILTS
    custom = {key: float(value) + 3.0 for key, value in _CONFIGURED_TILTS.items()}
    monkeypatch.setattr(config, "FACTOR_TILTS", custom)

    default = resolve_factor_tilts(no_tilts=False)
    _assert_tilt_map(default, custom)
    assert default is not custom

    flat = resolve_factor_tilts(no_tilts=True)
    _assert_tilt_map(flat, {key: 1.0 for key in custom})
    assert config.FACTOR_TILTS is custom
    _assert_tilt_map(dict(config.FACTOR_TILTS), custom)
    assert original is not custom


def test_no_tilts_override_restores_config_when_scoring_raises() -> None:
    saved = config.FACTOR_TILTS
    flat = {key: 1.0 for key in saved}
    with pytest.raises(RuntimeError, match="tilt probe"):
        with _apply_run_factor_tilts(flat, no_tilts=True):
            _assert_tilt_map(dict(config.FACTOR_TILTS), flat)
            assert config.FACTOR_TILTS is flat
            raise RuntimeError("tilt probe")
    assert config.FACTOR_TILTS is saved
    _assert_tilt_map(dict(config.FACTOR_TILTS), _CONFIGURED_TILTS)


def test_scorer_default_path_reads_config_factor_tilts(monkeypatch) -> None:
    """Expected factor return scales with the live config dict, not a baked-in copy."""
    index = pd.period_range("2020-01", periods=3, freq="M")
    states = pd.DataFrame(
        {
            "alpha": [0.0, 0.0, 0.0],
            "beta_mkt": [0.0, 0.0, 0.0],
            "beta_smb": [0.0, 0.0, 0.0],
            "beta_hml": [1.0, 1.0, 1.0],
            "beta_rmw": [0.0, 0.0, 0.0],
            "beta_cma": [0.0, 0.0, 0.0],
            "beta_wml": [0.0, 0.0, 0.0],
        },
        index=index,
    )
    predictions = {factor: 0.0 for factor in config.TARGET_FACTORS}
    predictions["HML"] = 0.10
    seen: dict[str, float] = {}

    def _capture(scores_df, *args, **kwargs):
        seen["expected"] = float(scores_df["Expected_Factor_Return_3M"].iloc[0])
        return pd.DataFrame()

    monkeypatch.setattr("modules.fund_scorer.attach_horizon_volatility", lambda df, prices: df)
    monkeypatch.setattr("modules.fund_scorer.construct_portfolio", _capture)

    monkeypatch.setitem(config.FACTOR_TILTS, "HML", 1.5)
    score_and_rank_funds(
        {"AAA": states},
        {"predictions": predictions},
        prices=pd.DataFrame({"AAA": [0.01, 0.02, -0.01]}),
    )
    assert seen["expected"] == pytest.approx(0.15)

    monkeypatch.setitem(config.FACTOR_TILTS, "HML", 1.0)
    score_and_rank_funds(
        {"AAA": states},
        {"predictions": predictions},
        prices=pd.DataFrame({"AAA": [0.01, 0.02, -0.01]}),
    )
    assert seen["expected"] == pytest.approx(0.10)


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


def _patch_offline_run(monkeypatch, seen: list[dict]) -> None:
    vintages = pd.DataFrame()
    vintages.attrs["macro_vintage_source"] = "revised_fallback"
    monkeypatch.setattr(
        "run_walkforward_backtest.fetch_macro_vintages",
        lambda *args, **kwargs: vintages,
    )
    monkeypatch.setattr(
        "run_walkforward_backtest.fetch_all_data",
        lambda *args, **kwargs: _offline_panel(),
    )
    monkeypatch.setattr(
        "run_walkforward_backtest.run_kalman_filter_regressions",
        lambda *args, **kwargs: {},
    )
    monkeypatch.setattr(
        "run_walkforward_backtest.generate_factor_forecasts",
        lambda *args, **kwargs: {"predictions": {}},
    )
    monkeypatch.setattr("run_walkforward_backtest.universe_asof", lambda *args, **kwargs: ["AAA"])
    monkeypatch.setattr(
        "run_walkforward_backtest.backtest_tickers",
        lambda explicit=None: ["AAA"],
    )

    def _score(*args, **kwargs):
        seen.append(
            {
                "values": {key: float(config.FACTOR_TILTS[key]) for key in config.FACTOR_TILTS},
                "ident": id(config.FACTOR_TILTS),
            }
        )
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    monkeypatch.setattr("run_walkforward_backtest.score_and_rank_funds", _score)


def _summary(artifact_dir, period_id: str = "COVID") -> dict:
    return json.loads((artifact_dir / period_id / "summary.json").read_text(encoding="utf-8"))


def test_cli_no_tilts_forces_ones_and_default_reads_config(monkeypatch, tmp_path, capsys) -> None:
    custom = {key: float(value) + 3.0 for key, value in _CONFIGURED_TILTS.items()}
    monkeypatch.setattr(config, "FACTOR_TILTS", custom)
    seen: list[dict] = []
    _patch_offline_run(monkeypatch, seen)

    default_dir = tmp_path / "default"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_walkforward_backtest.py",
            "--period",
            "COVID",
            "--start",
            "2020-01-31",
            "--end",
            "2020-04-30",
            "--step-months",
            "1",
            "--cost-bps",
            "0",
            "--artifact-dir",
            str(default_dir),
        ],
    )
    main()
    assert seen, "scoring never ran, so the flag could not reach FACTOR_TILTS"
    assert all(row["ident"] == id(custom) for row in seen)
    for row in seen:
        _assert_tilt_map(row["values"], custom)
    default_summary = _summary(default_dir)
    _assert_tilt_map(default_summary["factor_tilts"], custom)
    assert default_summary["no_tilts"] is False
    default_out = capsys.readouterr().out
    assert "Factor tilts:" in default_out
    assert "--no-tilts" not in default_out
    assert config.FACTOR_TILTS is custom
    n_default = len(seen)

    flat_dir = tmp_path / "flat"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_walkforward_backtest.py",
            "--period",
            "COVID",
            "--start",
            "2020-01-31",
            "--end",
            "2020-04-30",
            "--step-months",
            "1",
            "--cost-bps",
            "0",
            "--no-tilts",
            "--artifact-dir",
            str(flat_dir),
        ],
    )
    main()
    flat_rows = seen[n_default:]
    assert flat_rows
    ones = {key: 1.0 for key in custom}
    for row in flat_rows:
        _assert_tilt_map(row["values"], ones)
        assert row["ident"] != id(custom)
    flat_summary = _summary(flat_dir)
    _assert_tilt_map(flat_summary["factor_tilts"], ones)
    assert flat_summary["no_tilts"] is True
    printed = capsys.readouterr().out
    assert "--no-tilts" in printed
    assert config.FACTOR_TILTS is custom
    _assert_tilt_map(dict(config.FACTOR_TILTS), custom)
