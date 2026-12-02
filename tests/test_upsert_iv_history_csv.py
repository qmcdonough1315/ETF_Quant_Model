"""Hardened upsert_iv_history_csv: column whitelist, NaN filter, dry-run."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load():
    path = ROOT / "scripts" / "upsert_iv_history_csv.py"
    spec = importlib.util.spec_from_file_location("upsert_iv_history_csv_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _row(**overrides):
    base = {
        "as_of_date": "2026-01-02",
        "ticker": "XLRE",
        "atm_iv": 0.21,
        "dte": 30,
        "call_iv": 0.2,
        "put_iv": 0.22,
        "spot": 40.0,
        "call_strike": 40.0,
        "put_strike": 40.0,
        "call_mid": 0.5,
        "put_mid": 0.5,
        "source": "databento_cbbo",
        "rate": 0.04,
        "dividend_yield": 0.01,
        "iv_pricing": "dtb3_ttm",
        "atm_iv_r0q0": 0.19,
        "call_iv_r0q0": 0.18,
        "put_iv_r0q0": 0.2,
    }
    base.update(overrides)
    return base


def test_prepare_frame_drops_r0q0_and_nan_atm():
    mod = _load()
    df = pd.DataFrame(
        [
            _row(),
            _row(ticker="SPY", atm_iv=float("nan")),
        ]
    )
    cleaned, stats = mod.prepare_frame(df, allow_source=frozenset())
    assert list(cleaned.columns) == list(mod.TABLE_COLUMNS)
    assert "atm_iv_r0q0" in stats["dropped_columns"]
    assert len(cleaned) == 1
    assert stats["dropped_null_atm_iv"] == 1


def test_prepare_frame_rejects_unknown_source_without_allow():
    mod = _load()
    df = pd.DataFrame([_row(source="legacy_feed")])
    cleaned, stats = mod.prepare_frame(df, allow_source=frozenset())
    assert cleaned.empty
    assert stats["dropped_invalid_source"] == 1


def test_main_dry_run_glob_prints_counts_no_upload(
    monkeypatch, tmp_path, capsys
):
    mod = _load()
    csv_path = tmp_path / "atm_iv_databento_xlre_repriced.csv"
    pd.DataFrame([_row(), _row(as_of_date="2026-01-03")]).to_csv(csv_path, index=False)

    def fail_upsert(_df, *, log_prefix):
        raise AssertionError("upsert must not run in --dry-run")

    monkeypatch.setattr(mod, "upsert_frame_or_raise", fail_upsert)
    monkeypatch.setattr(mod, "run_schema_preflight", lambda: (_ for _ in ()).throw(
        AssertionError("schema preflight must not run in --dry-run")
    ))

    pattern = str(tmp_path / "atm_iv_databento_*_repriced.csv")
    code = mod.main(["--dry-run", "--glob", pattern])
    assert code == 0
    out = capsys.readouterr().out
    assert "dropped columns:" in out
    assert "atm_iv_r0q0" in out
    assert "rows=2" in out
    assert "ticker=XLRE" in out


def test_main_upsert_whitelisted_columns_only(monkeypatch, tmp_path, capsys):
    mod = _load()
    csv_path = tmp_path / "rows.csv"
    pd.DataFrame([_row()]).to_csv(csv_path, index=False)

    uploaded: list[pd.DataFrame] = []

    def fake_upsert(df, *, log_prefix):
        uploaded.append(df.copy())
        return len(df)

    monkeypatch.setattr(mod, "run_schema_preflight", lambda: None)
    monkeypatch.setattr(mod, "upsert_frame_or_raise", fake_upsert)

    code = mod.main([str(csv_path)])
    assert code == 0
    assert len(uploaded) == 1
    assert list(uploaded[0].columns) == list(mod.TABLE_COLUMNS)
    assert "atm_iv_r0q0" not in uploaded[0].columns


def test_main_requires_path_or_glob():
    mod = _load()
    with pytest.raises(SystemExit):
        mod.main([])