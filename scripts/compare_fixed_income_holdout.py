#!/usr/bin/env python3
"""Compare HOLD_OUT with FIXED_INCOME_FACTORS off and on.

Writes data/research_card/fixed_income_factors_holdout/summary.json with both
walk-forward results. Does not change the config default and does not write
to Supabase or call Databento.

HOLD_OUT refuses to run when ALFRED vintages are missing. This script passes
--allow-revised-macro only when FRED_API_KEY is unset and data/macro_vintages.csv
is empty, and it records that choice.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

import config
from modules.data_ingestion import (
    BOND_FACTORS_CACHE_PATH,
    load_macro_vintages,
)
from modules.research_card import write_json
from run_walkforward_backtest import run_walkforward_backtest


OUT = Path("data/research_card/fixed_income_factors_holdout/summary.json")
ARTIFACTS = Path("artifacts/fixed_income_holdout")


def _allow_revised_macro() -> bool:
    if os.environ.get("FRED_API_KEY", "").strip():
        return False
    cached = load_macro_vintages()
    return cached is None or cached.empty


def _metric(summary: dict, key: str):
    etf = summary.get("etf") or {}
    return etf.get(key)


def _compact_kalman(summary: dict) -> dict:
    kalman = dict(summary.get("kalman") or {})
    counts = []
    for snap in kalman.pop("per_rebalance", []) or []:
        per = snap.get("per_ticker") or {}
        n_bond = sum(1 for row in per.values() if row.get("factor_set") == "bond")
        counts.append(
            {
                "rebalance_date": snap.get("rebalance_date"),
                "n_tickers": snap.get("n_tickers"),
                "n_bond_factor_set": n_bond,
                "avg_obs_variance": snap.get("avg_obs_variance"),
                "avg_month_to_month_beta_change": snap.get("avg_month_to_month_beta_change"),
            }
        )
    kalman["rebalance_bond_counts"] = counts
    return kalman


def _compact(summary: dict) -> dict:
    keep = (
        "period_id",
        "start",
        "end",
        "coverage",
        "n_error_windows",
        "etf",
        "benchmarks",
        "horizon_label",
        "cost_bps_one_way",
        "survivorship_complete",
        "macro_vintage_source",
        "fixed_income_factors",
    )
    out = {key: summary.get(key) for key in keep}
    out["kalman"] = _compact_kalman(summary)
    return out


def _bond_history() -> dict:
    path = Path(BOND_FACTORS_CACHE_PATH)
    if not path.exists():
        return {"cache": str(path), "present": False}
    raw = pd.read_csv(path, parse_dates=["Date"]).set_index("Date").sort_index()
    info = {
        "cache": str(path),
        "present": True,
        "term_source": None if "term_source" not in raw.columns else str(raw["term_source"].iloc[-1]),
        "corporate_series": config.BOND_CORPORATE_TR_SERIES,
        "yield_series": config.BOND_TERM_YIELD_SERIES,
        "treasury_tr_series": config.BOND_TREASURY_TR_SERIES,
        "duration": config.BOND_TERM_DURATION,
    }
    for column in ("TERM", "DEF"):
        present = raw[column].dropna()
        info[column] = {
            "monthly_returns": int(len(present)),
            "years": round(len(present) / 12.0, 2),
            "start": None if present.empty else str(present.index.min().date()),
            "end": None if present.empty else str(present.index.max().date()),
        }
    return info


def _run(switch: bool, allow_revised: bool) -> dict:
    config.FIXED_INCOME_FACTORS = switch
    label = "on" if switch else "off"
    results = run_walkforward_backtest(
        period_id="HOLD_OUT",
        start_date=config.BACKTEST_PERIODS["HOLD_OUT"]["start"],
        end_date=config.BACKTEST_PERIODS["HOLD_OUT"].get("end"),
        rebalance_step_months=int(
            config.BACKTEST_PERIODS["HOLD_OUT"].get("rebalance_step_months")
            or config.FORECAST_HORIZON_MONTHS
        ),
        artifact_dir=ARTIFACTS / label,
        allow_revised_macro=allow_revised,
        fail_on_error=True,
    )
    summary_path = ARTIFACTS / label / "HOLD_OUT" / "summary.json"
    payload = json_load(summary_path)
    payload["artifact"] = str(summary_path)
    _ = results
    return payload


def json_load(path: Path) -> dict:
    import json

    return json.loads(Path(path).read_text())


def main() -> None:
    allow_revised = _allow_revised_macro()
    previous = bool(config.FIXED_INCOME_FACTORS)
    try:
        off = _run(False, allow_revised)
        on = _run(True, allow_revised)
    finally:
        config.FIXED_INCOME_FACTORS = previous

    def _pair(key: str) -> dict:
        return {"off": _metric(off, key), "on": _metric(on, key)}

    payload = {
        "period_id": "HOLD_OUT",
        "default_fixed_income_factors": False,
        "note": (
            "Research comparison only. FIXED_INCOME_FACTORS stays False until "
            "this HOLD_OUT pair is reviewed. Alternatives stay on the six equity "
            "factors in both runs. Fixed-income names use [Mkt_RF, TERM, DEF] "
            "only when TERM and DEF cover the Kalman seed; otherwise they stay "
            "on the six equity factors."
        ),
        "allow_revised_macro": allow_revised,
        "fred_verification": {
            "checked_on": "2026-11-30",
            "corporate_series": "BAMLCC0A0CMTRIV",
            "corporate_observations": 784,
            "corporate_years": 2.99,
            "corporate_span": "2023-12-01 to 2026-11-27",
            "yield_series": "DGS10",
            "yield_observations": 7751,
            "yield_years": 30.98,
            "yield_span": "1995-12-01 to 2026-11-25",
            "treasury_total_return_series": None,
            "term_method": "dgs10_duration",
            "duration": 8.0,
            "note": (
                "FRED returned 2.99 years of BAMLCC0A0CMTRIV (ICE truncated ICE BofA "
                "total-return history to about three years in April 2026). No ICE BofA "
                "US Treasury total-return index on FRED reaches the 1996 model start. "
                "The Nasdaq Compoundr 10-year total-return index starts 2025-07-16 and "
                "is not used."
            ),
        },
        "bond_factors": _bond_history(),
        "off": _compact(off),
        "on": _compact(on),
        "comparison": {
            "total_return": _pair("total_return"),
            "sharpe": _pair("sharpe"),
            "ann_vol": _pair("ann_vol"),
            "max_drawdown": _pair("max_drawdown"),
            "final_value": _pair("final_value"),
            "hit_rate_vs_benchmark": _pair("hit_rate_vs_benchmark"),
            "n_error_windows": {"off": off.get("n_error_windows"), "on": on.get("n_error_windows")},
        },
    }
    write_json(OUT, payload)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
