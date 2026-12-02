#!/usr/bin/env python3
"""Upsert a local ATM IV CSV into Supabase option_iv_history."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import pandas as pd

from modules.thetadata_iv_bootstrap import upsert_supabase


def _check_supabase_module():
    path = Path(__file__).with_name("check_supabase.py")
    spec = importlib.util.spec_from_file_location("_check_supabase_iv", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv_path",
        type=Path,
        nargs="?",
        default=Path("data/option_iv_history/atm_iv_bootstrap.csv"),
    )
    args = parser.parse_args()
    chk = _check_supabase_module()
    chk._require_supabase_env()
    client = chk._client_from_env()
    if chk.run_schema(client) != 0:
        raise SystemExit(1)
    df = pd.read_csv(args.csv_path)
    n = upsert_supabase(df)
    print(f"upserted {n} rows from {args.csv_path}")


if __name__ == "__main__":
    main()