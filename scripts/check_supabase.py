#!/usr/bin/env python3
"""Read-only connectivity check for the factor_predictions table.

Reads SUPABASE_URL and SUPABASE_KEY from the environment and selects a
single row. Does not insert, update, or delete.

Usage:
  PYTHONPATH=. python3 scripts/check_supabase.py
"""

from __future__ import annotations

import os
import sys

# Operational script: pytest must not collect it as a test module.
__test__ = False

_REQUIRED_ENV = ("SUPABASE_URL", "SUPABASE_KEY")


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


def main() -> int:
    url, key = _require_supabase_env()
    from supabase import create_client

    client = create_client(url, key)
    response = client.table("factor_predictions").select("*").limit(1).execute()
    rows = list(response.data or [])
    print(f"factor_predictions read ok; rows returned: {len(rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
