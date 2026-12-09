#!/usr/bin/env python3
"""
Report-only supply-shock gate.

Reads ``data/supply_shock/gate_inputs.csv`` and prints pass or fail for each
screening-table row. A name fails when either exclusion rule hits:

- spot trap: ``contracted_test == fail`` and ``value_added_test != pass``
- leverage trap or credit not confirming: ``balance_sheet_credit_test == fail``

The moat column stays on the seed and is not an exclusion rule. This script
does not import the scorer, call Supabase, or download market data.

Rows stack by ``(ticker, gate_inputs_asof)``. ``--asof`` (default: latest date
in the file) keeps, per ticker, the newest row with ``gate_inputs_asof`` on or
before that date. Optional ``reported_numbers_test`` and ``contract_status``
columns are data only and do not change the gate result.

  PYTHONPATH=. python scripts/supply_gate.py
  PYTHONPATH=. python scripts/supply_gate.py --asof 2026-11-30
  PYTHONPATH=. python scripts/supply_gate.py --inputs data/supply_shock/gate_inputs.csv
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUTS = REPO_ROOT / "data" / "supply_shock" / "gate_inputs.csv"

COLUMNS = (
    "ticker",
    "contracted_test",
    "moat_test",
    "value_added_test",
    "balance_sheet_credit_test",
    "spot_revenue_share_est",
    "demand_segment",
    "marky_verdict",
    "gate_inputs_asof",
    "source_path",
)

# Present on dated screens for later use; ignored by exclusion rules.
OPTIONAL_COLUMNS = (
    "reported_numbers_test",
    "contract_status",
)

TEST_COLUMNS = (
    "contracted_test",
    "moat_test",
    "value_added_test",
    "balance_sheet_credit_test",
)

ALLOWED_TESTS = frozenset({"pass", "fail", "mixed", "unverified"})

SPOT_TRAP = "spot_trap"
LEVERAGE_OR_CREDIT = "leverage_or_credit"

# Filing figures Marky left on the 20 Nov fetch. Every other 29 Nov row uses SCREENING_ASOF.
FILING_ASOF = "2026-11-20"
FILING_ASOF_TICKERS = frozenset({"UAMY", "VNP.TO"})
SCREENING_ASOF = "2026-11-29"
DEC6_ASOF = "2026-12-06"
SOURCE_PATH = "markets/weekly/2026-11-29.md"
DEC6_SOURCE_PATH = "markets/weekly/2026-12-06.md"


def _parse_asof(raw: str) -> str:
    try:
        datetime.strptime(raw, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"asof must be YYYY-MM-DD, got {raw!r}") from exc
    return raw


def load_gate_inputs(path: Path | None = None) -> pd.DataFrame:
    """Load the seed. Blank spot-share cells stay blank. Bad enums raise."""
    csv_path = DEFAULT_INPUTS if path is None else Path(path)
    frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    missing = [name for name in COLUMNS if name not in frame.columns]
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {', '.join(missing)}")
    allowed = set(COLUMNS) | set(OPTIONAL_COLUMNS)
    extra = [name for name in frame.columns if name not in allowed]
    if extra:
        raise ValueError(f"{csv_path} has unexpected columns: {', '.join(extra)}")
    keep = [name for name in list(COLUMNS) + list(OPTIONAL_COLUMNS) if name in frame.columns]
    frame = frame.loc[:, keep].copy()
    if frame.empty:
        raise ValueError(f"{csv_path} has no rows")
    if frame["ticker"].eq("").any():
        raise ValueError(f"{csv_path} tickers must be non-empty")
    if frame.duplicated(subset=["ticker", "gate_inputs_asof"]).any():
        raise ValueError(f"{csv_path} (ticker, gate_inputs_asof) pairs must be unique")
    for column in TEST_COLUMNS:
        bad = sorted(set(frame[column]) - ALLOWED_TESTS)
        if bad:
            raise ValueError(f"{column} has values outside pass|fail|mixed|unverified: {bad}")
    if "reported_numbers_test" in frame.columns:
        filled = frame.loc[frame["reported_numbers_test"].ne(""), "reported_numbers_test"]
        bad = sorted(set(filled) - ALLOWED_TESTS)
        if bad:
            raise ValueError(
                f"reported_numbers_test has values outside pass|fail|mixed|unverified: {bad}"
            )
    for raw in frame["spot_revenue_share_est"]:
        if raw == "":
            continue
        try:
            float(raw)
        except ValueError as exc:
            raise ValueError(f"spot_revenue_share_est must be blank or numeric, got {raw!r}") from exc
    for raw in frame["gate_inputs_asof"]:
        _parse_asof(raw)
    return frame


def select_asof(frame: pd.DataFrame, asof: str | None = None) -> pd.DataFrame:
    """Per ticker, keep the newest row with ``gate_inputs_asof`` <= ``asof``.

    When ``asof`` is None, use the latest date present in the frame.
    """
    if frame.empty:
        return frame.copy()
    cutoff = frame["gate_inputs_asof"].max() if asof is None else _parse_asof(asof)
    eligible = frame.loc[frame["gate_inputs_asof"] <= cutoff].copy()
    if eligible.empty:
        return eligible
    eligible["_row"] = range(len(eligible))
    eligible["_asof_ts"] = pd.to_datetime(eligible["gate_inputs_asof"])
    # Newest asof per ticker; keep the first-seen ticker order from the eligible set.
    first_pos = eligible.groupby("ticker", sort=False)["_row"].transform("min")
    eligible["_first_pos"] = first_pos
    eligible = eligible.sort_values(["ticker", "_asof_ts", "_row"], kind="mergesort")
    picked = eligible.groupby("ticker", sort=False, as_index=False).tail(1)
    picked = (
        picked.sort_values(["_first_pos", "_row"], kind="mergesort")
        .drop(columns=["_row", "_asof_ts", "_first_pos"])
        .reset_index(drop=True)
    )
    return picked


def exclusion_reasons(row) -> tuple[str, ...]:
    """Spot trap, then leverage-or-credit. Empty means the row passes."""
    contracted = str(row["contracted_test"]).strip()
    value_added = str(row["value_added_test"]).strip()
    balance = str(row["balance_sheet_credit_test"]).strip()
    reasons: list[str] = []
    if contracted == "fail" and value_added != "pass":
        reasons.append(SPOT_TRAP)
    if balance == "fail":
        reasons.append(LEVERAGE_OR_CREDIT)
    return tuple(reasons)


def gate_result(row) -> str:
    """``fail`` when either exclusion rule hits, otherwise ``pass``."""
    return "fail" if exclusion_reasons(row) else "pass"


def render(frame: pd.DataFrame) -> str:
    """One TSV line per ticker: ticker, asof, pass|fail, and the rule names."""
    lines = ["ticker\tasof\tresult\treasons"]
    for _, row in frame.iterrows():
        reasons = ",".join(exclusion_reasons(row))
        lines.append(
            f"{row['ticker']}\t{row['gate_inputs_asof']}\t{gate_result(row)}\t{reasons}"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        type=Path,
        default=DEFAULT_INPUTS,
        help="Gate-input CSV. Default is data/supply_shock/gate_inputs.csv",
    )
    parser.add_argument(
        "--asof",
        default=None,
        help="YYYY-MM-DD cutoff (default: latest gate_inputs_asof in the file)",
    )
    args = parser.parse_args(argv)
    frame = load_gate_inputs(args.inputs)
    selected = select_asof(frame, args.asof)
    sys.stdout.write(render(selected))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
