#!/usr/bin/env python3
"""Upsert local ATM IV CSVs into Supabase option_iv_history."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import pandas as pd

from modules.thetadata_iv_bootstrap import OptionIvUpsertError, upsert_frame_or_raise

TABLE_COLUMNS = (
    "as_of_date",
    "ticker",
    "atm_iv",
    "dte",
    "call_iv",
    "put_iv",
    "spot",
    "call_strike",
    "put_strike",
    "call_mid",
    "put_mid",
    "source",
    "rate",
    "dividend_yield",
    "iv_pricing",
)
KNOWN_SOURCES = frozenset({"databento_cbbo", "thetadata_eod"})


def _check_supabase_module():
    path = Path(__file__).with_name("check_supabase.py")
    spec = importlib.util.spec_from_file_location("_check_supabase_iv", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def resolve_input_paths(csv_paths: list[Path], glob_pattern: str | None) -> list[Path]:
    paths = [p for p in csv_paths if p is not None]
    if glob_pattern:
        glob_path = Path(glob_pattern)
        if glob_path.is_absolute():
            paths.extend(sorted(glob_path.parent.glob(glob_path.name)))
        else:
            paths.extend(sorted(Path().glob(glob_pattern)))
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in paths:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(path)
    return unique


def prepare_frame(
    df: pd.DataFrame,
    *,
    allow_source: frozenset[str],
) -> tuple[pd.DataFrame, dict[str, int | list[str]]]:
    """Whitelist columns, filter rows, and validate source."""
    stats: dict[str, int | list[str]] = {
        "dropped_columns": [],
        "dropped_null_atm_iv": 0,
        "dropped_null_ticker": 0,
        "dropped_null_as_of_date": 0,
        "dropped_invalid_source": 0,
        "dropped_empty_source": 0,
    }
    extra = [c for c in df.columns if c not in TABLE_COLUMNS]
    if extra:
        stats["dropped_columns"] = sorted(extra)
        df = df.drop(columns=extra)
    missing = [c for c in ("as_of_date", "ticker", "atm_iv", "source") if c not in df.columns]
    if missing:
        raise SystemExit(f"missing required columns: {', '.join(missing)}")

    null_atm = df["atm_iv"].isna()
    stats["dropped_null_atm_iv"] = int(null_atm.sum())
    df = df.loc[~null_atm]

    null_ticker = df["ticker"].isna() | (df["ticker"].astype(str).str.strip() == "")
    stats["dropped_null_ticker"] = int(null_ticker.sum())
    df = df.loc[~null_ticker]

    null_date = df["as_of_date"].isna() | (
        df["as_of_date"].astype(str).str.strip() == ""
    )
    stats["dropped_null_as_of_date"] = int(null_date.sum())
    df = df.loc[~null_date]

    source_text = df["source"].astype(str).str.strip()
    empty_source = source_text == ""
    stats["dropped_empty_source"] = int(empty_source.sum())
    df = df.loc[~empty_source]
    source_text = df["source"].astype(str).str.strip()

    allowed = KNOWN_SOURCES | allow_source
    bad_source = ~source_text.isin(allowed)
    stats["dropped_invalid_source"] = int(bad_source.sum())
    df = df.loc[~bad_source]

    for col in TABLE_COLUMNS:
        if col not in df.columns:
            df[col] = None
    df = df.loc[:, list(TABLE_COLUMNS)]
    return df.reset_index(drop=True), stats


def print_prepare_stats(path: Path, stats: dict[str, int | list[str]]) -> None:
    dropped_cols = stats.get("dropped_columns") or []
    if dropped_cols:
        print(f"{path}: dropped columns: {', '.join(dropped_cols)}")
    for key in (
        "dropped_null_atm_iv",
        "dropped_null_ticker",
        "dropped_null_as_of_date",
        "dropped_empty_source",
        "dropped_invalid_source",
    ):
        count = int(stats.get(key, 0))
        if count:
            print(f"{path}: {key}={count}")


def print_dry_run_summary(path: Path, df: pd.DataFrame) -> None:
    print(f"{path}: rows={len(df)}")
    if df.empty:
        print(f"{path}: date_range=none")
        return
    dates = pd.to_datetime(df["as_of_date"], errors="coerce")
    min_d = dates.min()
    max_d = dates.max()
    min_s = min_d.date().isoformat() if pd.notna(min_d) else "none"
    max_s = max_d.date().isoformat() if pd.notna(max_d) else "none"
    print(f"{path}: date_range={min_s}..{max_s}")
    for ticker, grp in df.groupby("ticker", sort=True):
        td = pd.to_datetime(grp["as_of_date"], errors="coerce")
        tmin = td.min()
        tmax = td.max()
        tmin_s = tmin.date().isoformat() if pd.notna(tmin) else "none"
        tmax_s = tmax.date().isoformat() if pd.notna(tmax) else "none"
        print(
            f"{path}: ticker={ticker} rows={len(grp)} "
            f"date_range={tmin_s}..{tmax_s}"
        )


def run_schema_preflight() -> None:
    chk = _check_supabase_module()
    chk._require_supabase_env()
    client = chk._client_from_env()
    if chk.run_schema(client) != 0:
        raise SystemExit(1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv_paths",
        type=Path,
        nargs="*",
        help="One or more IV history CSV paths",
    )
    parser.add_argument(
        "--glob",
        dest="glob_pattern",
        metavar="PATTERN",
        help="Glob pattern for IV CSVs (cwd-relative), e.g. data/option_iv_history/*.csv",
    )
    parser.add_argument(
        "--allow-source",
        action="append",
        default=[],
        metavar="SOURCE",
        help="Additional allowed source value (repeatable)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print per-file and per-ticker counts and date ranges; do not upload",
    )
    args = parser.parse_args(argv)

    paths = resolve_input_paths(list(args.csv_paths), args.glob_pattern)
    if not paths:
        parser.error("provide at least one csv path or --glob")

    allow_source = frozenset(s.strip() for s in args.allow_source if s and s.strip())

    if not args.dry_run:
        run_schema_preflight()

    total = 0
    for path in paths:
        if not path.is_file():
            print(f"{path}: skip (not a file)", file=sys.stderr)
            continue
        df = pd.read_csv(path)
        cleaned, stats = prepare_frame(df, allow_source=allow_source)
        print_prepare_stats(path, stats)
        if args.dry_run:
            print_dry_run_summary(path, cleaned)
            continue
        if cleaned.empty:
            print(f"{path}: upserted 0 rows (nothing left after filters)")
            continue
        try:
            n = upsert_frame_or_raise(cleaned, log_prefix="[upsert-iv-csv]")
        except OptionIvUpsertError:
            return 1
        total += n
        print(f"{path}: upserted {n} rows")
    if not args.dry_run:
        print(f"total upserted {total} rows from {len(paths)} file(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())