#!/usr/bin/env python3
"""
Weekly SPDR sector rotation screen. Report-only and deterministic (no LLM).

Writes ``<out-dir>/YYYY-MM-DD.md`` and ``<out-dir>/YYYY-MM-DD.csv`` for the
week-ending as-of date. Prices are Yahoo adjusted daily closes; macro series
are keyless FRED. A failed download falls back to the local cache; a series
with no data is marked missing and the run still completes.

  PYTHONPATH=. python3 scripts/run_sector_screen.py
  PYTHONPATH=. python3 scripts/run_sector_screen.py --asof 2026-12-04
  PYTHONPATH=. python3 scripts/run_sector_screen.py --out-dir /workspace/markets/sectors/screen/

Exit status is 0 when the files were written with sector prices, 1 when the
files were written but SPY or every sector was missing, 2 for a bad --asof.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sector_screen import loaders, render, screen, universe  # noqa: E402

DEFAULT_OUT_DIR = REPO_ROOT / "data" / "sector_screen"
DEFAULT_CACHE_DIR = DEFAULT_OUT_DIR / "cache"


def parse_asof(text: str | None, now=None) -> pd.Timestamp:
    if not text:
        return screen.most_recent_completed_friday(now)
    try:
        asof = pd.Timestamp(text).normalize()
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"--asof must be YYYY-MM-DD, got {text!r}") from exc
    if not screen.close_has_settled(asof, now):
        raise argparse.ArgumentTypeError(
            f"--asof {asof.date()} has not closed yet in {universe.MARKET_TZ} "
            f"(settles at {universe.CLOSE_SETTLED_HOUR_ET}:00)"
        )
    return asof


def run(
    asof: pd.Timestamp,
    out_dir: Path,
    cache_dir: Path,
    *,
    offline: bool = False,
    price_downloader=loaders.download_prices,
    fred_downloader=loaders.download_fred,
) -> tuple[screen.ScreenResult, Path, Path]:
    prices, sources = loaders.load_prices(
        universe.price_tickers(), asof, cache_dir, offline=offline, downloader=price_downloader
    )
    fred = {
        spec.series_id: loaders.load_fred(
            spec.series_id, asof, cache_dir, offline=offline, downloader=fred_downloader
        )
        for spec in universe.FRED_SERIES
    }
    result = screen.run_screen(prices, fred, asof, price_sources=sources)
    md_path, csv_path = render.write_outputs(result, out_dir)
    return result, md_path, csv_path


def summary_text(result: screen.ScreenResult) -> str:
    md = render.build_markdown(result)
    head = md.split("\n## Sector ranking")[0]
    return head.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--asof",
        default=None,
        help="Week-ending date YYYY-MM-DD. Default: most recent completed Friday (America/New_York).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory. Default: {DEFAULT_OUT_DIR.relative_to(REPO_ROOT)}/",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Download cache. Default: data/sector_screen/cache/ (git-ignored).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use the cache only; make no network calls.",
    )
    args = parser.parse_args(argv)
    try:
        asof = parse_asof(args.asof)
    except argparse.ArgumentTypeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    result, md_path, csv_path = run(asof, args.out_dir, args.cache_dir, offline=args.offline)
    print(summary_text(result))
    print(f"\nWrote {md_path}\nWrote {csv_path}")
    if result.last_session is None or result.sectors["rs_4w"].isna().all():
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
