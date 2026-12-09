#!/usr/bin/env python3
"""
Download Databento OPRA EOD NBBO (cbbo-1m, 15:50–16:00 ET) for Phase 1 ETFs,
reduce to ATM ~30 DTE IV, write option_iv_history-compatible CSV.

Safety: estimates cost first and refuses to run if estimate > --budget unless
--force or --backwards. Live pulls still stop when get_cost exhausts --budget.
An existing --artifact is merged (newest as_of_date+ticker wins) unless
--overwrite. Requires DATABENTO_API_KEY for live pulls. --upsert stays off
unless passed.

When FRED_API_KEY is set, run_bootstrap passes the DTB3 rate map and each
ticker's trailing twelve-month dividend yield through to pick_atm_iv_for_day.
When the key is missing, the job warns and keeps r=0 and q=0.

``--days-from-gaps`` fetches that CSV in one process: one Databento client,
one upfront estimate, and ``--budget`` applied across every day. Days already
present in ``--skip-existing`` with a non-null atm_iv are not requested.
The gaps file may be ``ticker,day,reason`` or ``symbol,date``. Fetch order is
the file order, and each day is attempted once. A reason of no trades, no
strikes near spot, spot missing, or no ATM IV row is not requested again.
API errors are. Results still merge on (as_of_date, ticker) unless
``--overwrite``.

Default ``--artifact`` directory: ``ETF_IV_HISTORY_DIR`` if set, else
``/Users/Quinn/Developer/ETF_Quant_Model/data/option_iv_history`` when that
directory exists, else repo-relative ``data/option_iv_history``.

Example:
  PYTHONPATH=. python3 scripts/run_databento_iv_bootstrap.py --cost-only
  PYTHONPATH=. python3 scripts/run_databento_iv_bootstrap.py --tickers SPY --start 2024-01-01 --end 2024-01-31
  PYTHONPATH=. python3 scripts/run_databento_iv_bootstrap.py \\
    --tickers SPY,QQQ,IWM --start 2019-11-10 --end 2026-11-20 \\
    --budget 125 --backwards
  PYTHONPATH=. python3 scripts/run_databento_iv_bootstrap.py \\
    --days-from-gaps /Users/Quinn/Developer/ETF_Quant_Model/data/option_iv_history/atm_iv_databento.gaps.csv \\
    --skip-existing /Users/Quinn/Developer/ETF_Quant_Model/data/option_iv_history/atm_iv_databento.csv \\
    --artifact /Users/Quinn/Developer/ETF_Quant_Model/data/option_iv_history/atm_iv_databento.csv \\
    --budget 125
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.databento_iv_bootstrap import (
    DEFAULT_BUDGET_USD,
    DEFAULT_END,
    DEFAULT_START,
    default_iv_artifact_path,
    estimate_explicit_eod_usd,
    latest_weekday,
    resolve_explicit_pairs,
    run_bootstrap,
    run_cost_estimate,
)
from modules.options_sleeve import PHASE1_OPTIONABLE_ETFS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tickers",
        default=",".join(PHASE1_OPTIONABLE_ETFS),
    )
    parser.add_argument("--start", type=date.fromisoformat, default=DEFAULT_START)
    parser.add_argument(
        "--end",
        type=date.fromisoformat,
        default=None,
        help=(
            "Inclusive end date (default: latest weekday on or before today "
            "in America/New_York, stepping back one weekday when the clock is "
            f"before 16:15 ET; {DEFAULT_END} without --backwards)"
        ),
    )
    parser.add_argument("--budget", type=float, default=DEFAULT_BUDGET_USD)
    parser.add_argument(
        "--artifact",
        type=Path,
        default=None,
        help=(
            "Output CSV path (default: "
            f"{default_iv_artifact_path()} — ETF_IV_HISTORY_DIR if set, else "
            "/Users/Quinn/Developer/ETF_Quant_Model/data/option_iv_history "
            "when that directory exists, else repo-relative data/option_iv_history)"
        ),
    )
    parser.add_argument(
        "--cost-only",
        action="store_true",
        help="Only write the cost estimate (no download)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow download even if estimate exceeds budget (still stops when live costs exhaust budget)",
    )
    parser.add_argument(
        "--backwards",
        action="store_true",
        help=(
            "Fill newest→oldest, day-major across tickers, until --budget is "
            "exhausted (skips the upfront estimate hard-stop)"
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Replace --artifact with this run's rows. Default merges into an "
            "existing file and keeps the newest row per (as_of_date, ticker)."
        ),
    )
    parser.add_argument(
        "--days-from-gaps",
        type=Path,
        default=None,
        help=(
            "CSV of ticker/day pairs to fetch once each, in file order. "
            "Accepts ticker,day[,reason] or symbol,date. Rows already marked "
            "no trades, no strikes near spot, spot missing, or no ATM IV row "
            "are not requested. API errors are retried. --start/--end do not "
            "choose the days, and --backwards does not reverse the file. "
            "One client, one upfront estimate, --budget across the whole run."
        ),
    )
    parser.add_argument(
        "--skip-existing",
        type=Path,
        default=None,
        help=(
            "IV artifact to consult before estimating or downloading. Drop any "
            "(ticker, as_of_date) that already has a non-null atm_iv."
        ),
    )
    parser.add_argument(
        "--upsert",
        action="store_true",
        help="Upsert into Supabase option_iv_history when credentials exist",
    )
    args = parser.parse_args()
    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    if args.artifact is None:
        args.artifact = default_iv_artifact_path()
    end = args.end
    if end is None:
        end = latest_weekday() if args.backwards else DEFAULT_END

    if args.cost_only and args.days_from_gaps is not None:
        pairs, skipped_filled, skipped_permanent = resolve_explicit_pairs(
            args.days_from_gaps, args.skip_existing
        )
        est = estimate_explicit_eod_usd(len(pairs))
        print(
            f"[databento-iv] {len(pairs)} ticker-days "
            f"({skipped_filled} already had atm_iv, "
            f"{skipped_permanent} permanent gaps not retried); "
            f"upfront EOD estimate ${est:.2f} (budget ${float(args.budget):.2f})"
        )
        return

    if args.cost_only:
        run_cost_estimate(
            tickers=tickers,
            start=args.start,
            end=end,
            budget_usd=float(args.budget),
        )
        return

    run_bootstrap(
        tickers,
        start=args.start,
        end=end,
        budget_usd=float(args.budget),
        artifact_path=args.artifact,
        upsert=bool(args.upsert),
        force=bool(args.force),
        backwards=bool(args.backwards),
        overwrite=bool(args.overwrite),
        days_from_gaps=args.days_from_gaps,
        skip_existing=args.skip_existing,
    )


if __name__ == "__main__":
    main()
