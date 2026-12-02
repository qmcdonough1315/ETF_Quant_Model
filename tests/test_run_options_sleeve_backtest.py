"""CLI artifacts: repo-local defaults and summary.json settings record."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import config
from run_options_sleeve_backtest import default_options_sleeve_artifact, main


def _mini_iv_csv(path: Path, *, n: int = 130) -> None:
    dates = pd.bdate_range("2024-10-01", periods=n)
    rows = []
    for ticker in ("SPY", "QQQ", "XLK"):
        for i, d in enumerate(dates):
            rows.append(
                {
                    "as_of_date": d.strftime("%Y-%m-%d"),
                    "ticker": ticker,
                    "atm_iv": 0.18 + 0.04 * abs(np.sin(i / 11.0)),
                    "spot": 100.0 + i * 0.05,
                    "source": "databento_cbbo",
                    "iv_pricing": "r0q0",
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)


def _mini_prices() -> pd.DataFrame:
    dates = pd.bdate_range("2024-09-01", periods=160)
    idx = np.arange(len(dates))
    cols = {
        "SPY": 500 + idx * 0.15,
        "QQQ": 430 + idx * 0.2,
        "XLK": 200 + idx * 0.1,
        "IWM": 200 + idx * 0.05,
        "XLF": 40 + idx * 0.02,
        "XLE": 85 + idx * 0.03,
        "XLV": 140 + idx * 0.04,
        "XLI": 115 + idx * 0.03,
        "XLY": 170 + idx * 0.05,
        "XLP": 75 + idx * 0.01,
        "XLU": 68 + idx * 0.01,
        "XLB": 88 + idx * 0.02,
        "XLRE": 42 + idx * 0.01,
        "XLC": 78 + idx * 0.02,
    }
    return pd.DataFrame(cols, index=dates)


def test_default_options_sleeve_artifact_under_repo():
    path = default_options_sleeve_artifact("IV_OVERLAP")
    assert str(path).startswith("artifacts/options_sleeve/")
    assert path.suffix == ".md"
    assert "/opt/cursor" not in str(path)


def test_main_writes_markdown_and_summary(monkeypatch, tmp_path: Path, capsys):
    iv_csv = tmp_path / "atm_iv_databento_mini.csv"
    _mini_iv_csv(iv_csv)
    out_md = tmp_path / "metrics.md"

    monkeypatch.setattr(
        "run_options_sleeve_backtest.fetch_daily_prices",
        lambda tickers, start, end: _mini_prices(),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_options_sleeve_backtest.py",
            "--iv-csv",
            str(iv_csv),
            "--start",
            "2025-01-02",
            "--end",
            "2025-02-28",
            "--artifact",
            str(out_md),
        ],
    )
    main()
    capsys.readouterr()
    summary = tmp_path / "summary.json"
    assert out_md.is_file()
    assert summary.is_file()

    payload = json.loads(summary.read_text(encoding="utf-8"))
    knobs = payload["options_knobs"]
    for key in (
        "OPTIONS_BACKTEST_HOLD_DTE",
        "OPTIONS_BACKTEST_OTM_PCT_25D",
        "OPTIONS_BACKTEST_OTM_PCT_18D",
        "OPTIONS_BACKTEST_IV_LOOKBACK_DAYS",
    ):
        assert key in knobs
        assert knobs[key] == getattr(config, key)

    if hasattr(config, "OPTIONS_BACKTEST_MAX_IV_STALE_DAYS"):
        assert "OPTIONS_BACKTEST_MAX_IV_STALE_DAYS" in knobs
    if hasattr(config, "OPTIONS_BACKTEST_IVR_MIN_OBS"):
        assert "OPTIONS_BACKTEST_IVR_MIN_OBS" in knobs

    assert payload["input_files"][0]["sha256"]
    assert payload["input_files"][0]["row_count"] > 0
    assert "SPY" in payload["iv_by_ticker"]
    assert "skips" in payload