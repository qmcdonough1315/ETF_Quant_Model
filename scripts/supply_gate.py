#!/usr/bin/env python3
"""
Report-only supply-shock gate.

Reads ``data/supply_shock/gate_inputs.csv`` and prints pass or fail for each
screening-table row. A name fails when either exclusion rule hits:

- spot trap: ``contracted_test == fail`` and ``value_added_test != pass``
- leverage trap or credit not confirming: ``balance_sheet_credit_test == fail``

The moat column stays on the seed and is not an exclusion rule. This script
does not import the scorer, call Supabase, or download market data.

The seed is the 29 Nov 2026 screening table (one row per name cell). Cells
map onto pass, fail, mixed, or unverified. UAMY and VNP.TO stay as of
20 Nov 2026 because those filing figures were not refreshed. Spot revenue
share is blank: that note does not give a share.

  PYTHONPATH=. python scripts/supply_gate.py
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

TEST_COLUMNS = (
    "contracted_test",
    "moat_test",
    "value_added_test",
    "balance_sheet_credit_test",
)

ALLOWED_TESTS = frozenset({"pass", "fail", "mixed", "unverified"})

SPOT_TRAP = "spot_trap"
LEVERAGE_OR_CREDIT = "leverage_or_credit"

# Filing figures Marky left on the 20 Nov fetch. Every other row is the 29 Nov note.
FILING_ASOF = "2026-11-20"
FILING_ASOF_TICKERS = frozenset({"UAMY", "VNP.TO"})
SCREENING_ASOF = "2026-11-29"
SOURCE_PATH = "markets/weekly/2026-11-29.md"


def load_gate_inputs(path: Path | None = None) -> pd.DataFrame:
    """Load the seed. Blank spot-share cells stay blank. Bad enums raise."""
    csv_path = DEFAULT_INPUTS if path is None else Path(path)
    frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    missing = [name for name in COLUMNS if name not in frame.columns]
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {', '.join(missing)}")
    extra = [name for name in frame.columns if name not in COLUMNS]
    if extra:
        raise ValueError(f"{csv_path} has unexpected columns: {', '.join(extra)}")
    frame = frame.loc[:, COLUMNS].copy()
    if frame.empty:
        raise ValueError(f"{csv_path} has no rows")
    if frame["ticker"].eq("").any() or frame["ticker"].duplicated().any():
        raise ValueError(f"{csv_path} tickers must be non-empty and unique")
    for column in TEST_COLUMNS:
        bad = sorted(set(frame[column]) - ALLOWED_TESTS)
        if bad:
            raise ValueError(f"{column} has values outside pass|fail|mixed|unverified: {bad}")
    for raw in frame["spot_revenue_share_est"]:
        if raw == "":
            continue
        try:
            float(raw)
        except ValueError as exc:
            raise ValueError(f"spot_revenue_share_est must be blank or numeric, got {raw!r}") from exc
    for raw in frame["gate_inputs_asof"]:
        try:
            datetime.strptime(raw, "%Y-%m-%d")
        except ValueError as exc:
            raise ValueError(f"gate_inputs_asof must be YYYY-MM-DD, got {raw!r}") from exc
    return frame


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
    """One TSV line per ticker: ticker, pass|fail, and the rule names."""
    lines = ["ticker\tresult\treasons"]
    for _, row in frame.iterrows():
        reasons = ",".join(exclusion_reasons(row))
        lines.append(f"{row['ticker']}\t{gate_result(row)}\t{reasons}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        type=Path,
        default=DEFAULT_INPUTS,
        help="Gate-input CSV. Default is data/supply_shock/gate_inputs.csv",
    )
    args = parser.parse_args(argv)
    frame = load_gate_inputs(args.inputs)
    sys.stdout.write(render(frame))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
