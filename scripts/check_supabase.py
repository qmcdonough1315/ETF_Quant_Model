#!/usr/bin/env python3
"""Read-only checks against Supabase.

Default mode selects a single factor_predictions row (connectivity).

--freshness checks, without writing:
  iv        option_iv_history max(as_of_date) for all Phase 1 tickers (14);
            SPY, QQQ, and IWM fail the job when stale; the other 11 warn only
  factors   factor_predictions has a row for today's execution_date
  all       both (default)

Prints dates and counts only. Never prints keys or URLs.

Usage:
  PYTHONPATH=. python3 scripts/check_supabase.py
  PYTHONPATH=. python3 scripts/check_supabase.py --freshness
  PYTHONPATH=. python3 scripts/check_supabase.py --freshness --checks iv
  PYTHONPATH=. python3 scripts/check_supabase.py --schema
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import date, datetime, timedelta

# Operational script: pytest must not collect it as a test module.
__test__ = False

_REQUIRED_ENV = ("SUPABASE_URL", "SUPABASE_KEY")
IV_TICKERS = ("SPY", "QQQ", "IWM")
MAX_IV_WEEKDAYS = 5
OPTION_IV_SCHEMA_COLUMNS = (
    "as_of_date,ticker,source,rate,dividend_yield,iv_pricing"
)
_SCHEMA_FIX_MESSAGE = (
    "::error::option_iv_history is missing rate/dividend_yield/iv_pricing. "
    "Apply the ALTER TABLE in supabase_option_iv_history.sql "
    "(rate, dividend_yield, iv_pricing) in the Supabase SQL editor."
)


def _require_supabase_env() -> tuple[str, str]:
    missing = [
        name for name in _REQUIRED_ENV if not (os.environ.get(name) or "").strip()
    ]
    if missing:
        listed = ", ".join(missing)
        raise SystemExit(
            "Missing required environment variable(s): "
            f"{listed}. Set SUPABASE_URL and SUPABASE_KEY before running "
            "this read-only check. Values are never printed."
        )
    return os.environ["SUPABASE_URL"].strip(), os.environ["SUPABASE_KEY"].strip()


def _client_from_env():
    url, key = _require_supabase_env()
    from supabase import create_client

    return create_client(url, key)


def weekday_gap(left: date, right: date) -> int:
    """Weekday steps from the earlier date through the later date.

    Same day is 0. Saturday → Monday is 1. Weekends are not counted.
    Exchange holidays are not a separate calendar.
    """
    if left > right:
        left, right = right, left
    gap = 0
    cursor = left
    while cursor < right:
        cursor += timedelta(days=1)
        if cursor.weekday() < 5:
            gap += 1
    return gap


def current_run_date() -> date:
    """Local date the factor exporter stamps on execution_date."""
    return datetime.now().date()


def _coerce_date(value) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text:
        return None
    return date.fromisoformat(text[:10])


def _read_failed(exc: BaseException) -> int:
    from modules.log_redaction import redact_secrets

    print(f"Supabase read failed: {redact_secrets(exc)}")
    return 1


def _missing_iv_pricing_columns(exc: BaseException) -> bool:
    """True when PostgREST reports absent rate/dividend_yield/iv_pricing columns."""
    text = str(exc)
    if "PGRST204" in text:
        return True
    lower = text.lower()
    if "could not find the" in lower and "column" in lower and "schema cache" in lower:
        return True
    if "column" in lower and "does not exist" in lower:
        return True
    code = getattr(exc, "code", None)
    if code == "PGRST204":
        return True
    for arg in getattr(exc, "args", ()) or ():
        if isinstance(arg, dict) and arg.get("code") == "PGRST204":
            return True
        if isinstance(arg, str) and "PGRST204" in arg:
            return True
    return False


def run_schema(client) -> int:
    """Verify option_iv_history exposes IV-pricing columns (read-only)."""
    try:
        (
            client.table("option_iv_history")
            .select(OPTION_IV_SCHEMA_COLUMNS)
            .limit(1)
            .execute()
        )
    except Exception as exc:  # noqa: BLE001
        if _missing_iv_pricing_columns(exc):
            print(_SCHEMA_FIX_MESSAGE)
            return 1
        return _read_failed(exc)
    print("schema ok")
    return 0


def iv_snapshot(client, ticker: str) -> tuple[date | None, int]:
    """Latest as_of_date and row count for one underlying. Select only."""
    response = (
        client.table("option_iv_history")
        .select("as_of_date", count="exact")
        .eq("ticker", ticker)
        .order("as_of_date", desc=True)
        .limit(1)
        .execute()
    )
    rows = list(response.data or [])
    count = response.count
    if count is None:
        count = len(rows)
    max_as_of = _coerce_date(rows[0].get("as_of_date")) if rows else None
    return max_as_of, int(count)


def factor_row_count(client, run_date: date) -> int:
    """Count factor_predictions rows for one execution_date. Select only."""
    response = (
        client.table("factor_predictions")
        .select("execution_date", count="exact")
        .eq("execution_date", run_date.isoformat())
        .limit(1)
        .execute()
    )
    if response.count is not None:
        return int(response.count)
    return len(list(response.data or []))


def run_freshness(
    client,
    *,
    check_iv: bool = True,
    check_factors: bool = True,
    run_date: date | None = None,
    settled: date | None = None,
    max_weekdays: int = MAX_IV_WEEKDAYS,
) -> int:
    """Print dates and counts. Return 0 when every requested check passes."""
    from modules.thetadata_iv_bootstrap import last_settled_eod_date

    if run_date is None:
        run_date = current_run_date()
    if settled is None:
        settled = last_settled_eod_date()

    from modules.options_sleeve import PHASE1_OPTIONABLE_ETFS

    failed = False
    try:
        if check_iv:
            for ticker in PHASE1_OPTIONABLE_ETFS:
                max_as_of, count = iv_snapshot(client, ticker)
                if max_as_of is None:
                    gap_text = "none"
                    fresh = False
                    shown = "none"
                else:
                    gap = weekday_gap(max_as_of, settled)
                    gap_text = str(gap)
                    fresh = gap <= max_weekdays
                    shown = max_as_of.isoformat()
                print(
                    "option_iv_history "
                    f"ticker={ticker} rows={count} max_as_of_date={shown} "
                    f"settled={settled.isoformat()} weekday_gap={gap_text}"
                )
                if not fresh:
                    if ticker in IV_TICKERS:
                        failed = True
                        print(
                            f"::error::option_iv_history freshness check failed for {ticker}"
                        )
                    else:
                        print(
                            "::warning::option_iv_history freshness check stale "
                            f"for {ticker}"
                        )
        if check_factors:
            rows = factor_row_count(client, run_date)
            print(
                "factor_predictions "
                f"execution_date={run_date.isoformat()} rows={rows}"
            )
            if rows < 1:
                failed = True
                print(
                    "::error::factor_predictions has no row for "
                    f"execution_date {run_date.isoformat()}"
                )
    except Exception as exc:  # noqa: BLE001
        return _read_failed(exc)
    return 1 if failed else 0


def _connectivity(client) -> int:
    try:
        response = client.table("factor_predictions").select("*").limit(1).execute()
    except Exception as exc:  # noqa: BLE001
        return _read_failed(exc)
    rows = list(response.data or [])
    print(f"factor_predictions read ok; rows returned: {len(rows)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--freshness",
        action="store_true",
        help="Read-only freshness check (dates and counts only).",
    )
    parser.add_argument(
        "--checks",
        choices=("all", "iv", "factors"),
        default="all",
        help="With --freshness, which tables to check (default: all).",
    )
    parser.add_argument(
        "--schema",
        action="store_true",
        help="Verify option_iv_history has rate/dividend_yield/iv_pricing columns.",
    )
    args = parser.parse_args(argv)
    _require_supabase_env()
    try:
        client = _client_from_env()
    except Exception as exc:  # noqa: BLE001
        return _read_failed(exc)
    if args.schema:
        return run_schema(client)
    if args.freshness:
        return run_freshness(
            client,
            check_iv=args.checks in ("all", "iv"),
            check_factors=args.checks in ("all", "factors"),
        )
    return _connectivity(client)


if __name__ == "__main__":
    sys.exit(main())
