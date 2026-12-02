#!/usr/bin/env python3
"""Reprice stored ATM IV CSVs with DTB3 and a trailing dividend yield.

Reads one or more existing CSVs that already have ``call_mid``, ``put_mid``,
strikes, ``spot`` and ``dte``. Writes ``<stem>_repriced.csv`` beside each
input. The original file is not overwritten. Original IVs are kept as
``atm_iv_r0q0``, ``call_iv_r0q0`` and ``put_iv_r0q0``. Recomputed values land
in ``atm_iv``, ``call_iv`` and ``put_iv``, with ``rate``, ``dividend_yield``
and ``iv_pricing='dtb3_ttm'``.

No ThetaData, Databento, or Supabase calls, and no ``--upsert`` flag. FRED
(DTB3) and yfinance (dividends and the unadjusted close) are the only network
calls. If FRED is unavailable, the process exits 1 and writes nothing.

Default inputs, when present under ``data/option_iv_history``:

- ``atm_iv_databento_core3.csv`` and any ``atm_iv_databento_<ticker>.csv``
- ``atm_iv_bootstrap.csv`` and ``atm_iv_refresh.csv`` when they have mid and
  strike columns

Files named ``*_repriced.csv`` or ``*.gaps.csv`` are skipped.

Examples:
  PYTHONPATH=. python3 scripts/reprice_iv_artifact.py
  PYTHONPATH=. python3 scripts/reprice_iv_artifact.py \\
    data/option_iv_history/atm_iv_databento_core3.csv
"""

from __future__ import annotations

import argparse
import math
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.black_scholes_iv import implied_volatility, rate_on_or_before
from modules.dividend_yield import trailing_dividend_yield
from modules.thetadata_iv_bootstrap import fetch_dtb3_rate_by_date

DEFAULT_DIR = ROOT / "data" / "option_iv_history"
REQUIRED = {
    "as_of_date",
    "ticker",
    "atm_iv",
    "call_iv",
    "put_iv",
    "spot",
    "dte",
    "call_strike",
    "put_strike",
    "call_mid",
    "put_mid",
}
THETA_NAMES = ("atm_iv_bootstrap.csv", "atm_iv_refresh.csv")


def discover_iv_csvs(directory: Path) -> list[Path]:
    """Databento artifacts plus ThetaData files that may carry mids and strikes.

    ``*_repriced.csv`` and ``*.gaps.csv`` are not inputs.
    """
    if not directory.is_dir():
        return []
    found: list[Path] = []
    seen: set[Path] = set()
    candidates = sorted(directory.glob("atm_iv_databento_*.csv"))
    candidates.extend(directory / name for name in THETA_NAMES)
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen or not path.is_file():
            continue
        name = path.name
        if name.endswith("_repriced.csv") or ".gaps." in name:
            continue
        seen.add(resolved)
        found.append(path)
    return found


def repriced_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}_repriced{path.suffix}")


def _as_date(value) -> Optional[date]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        return None
    return ts.date()


def _num(value) -> Optional[float]:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def _iv_pricing_needs_reprice(value) -> bool:
    """True when a row should be recomputed (missing iv_pricing or r0q0)."""
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    label = str(value).strip().lower()
    if not label:
        return True
    if label == "dtb3_ttm":
        return False
    return True


def _blank_r0q0(payload: dict) -> None:
    payload["atm_iv_r0q0"] = float("nan")
    payload["call_iv_r0q0"] = float("nan")
    payload["put_iv_r0q0"] = float("nan")


def _side_iv(
    price: Optional[float],
    spot: Optional[float],
    strike: Optional[float],
    time_years: float,
    right: str,
    rate: float,
    dividend_yield: float,
) -> Optional[float]:
    if price is None or spot is None or strike is None:
        return None
    if price <= 0 or spot <= 0 or strike <= 0 or time_years <= 0:
        return None
    return implied_volatility(
        price=price,
        spot=spot,
        strike=strike,
        time_years=time_years,
        right=right,
        rate=rate,
        dividend_yield=dividend_yield,
    )


def reprice_frame(
    frame: pd.DataFrame,
    rate_by_date: dict[date, float],
    dividend_yield=trailing_dividend_yield,
) -> tuple[pd.DataFrame, int, int]:
    """Return a new frame plus (repriced, already_priced) counts. ``frame`` is not modified."""
    rows = []
    columns = list(frame.columns)
    n_repriced = 0
    n_already_priced = 0
    for record in frame.itertuples(index=False, name=None):
        values = dict(zip(columns, record))
        as_of = _as_date(values.get("as_of_date"))
        ticker = str(values.get("ticker")).upper()
        if not _iv_pricing_needs_reprice(values.get("iv_pricing")):
            payload = dict(values)
            payload["as_of_date"] = (
                as_of.isoformat() if as_of is not None else payload.get("as_of_date")
            )
            payload["ticker"] = ticker
            _blank_r0q0(payload)
            rows.append(payload)
            n_already_priced += 1
            continue
        spot = _num(values.get("spot"))
        dte = _num(values.get("dte"))
        call_mid = _num(values.get("call_mid"))
        put_mid = _num(values.get("put_mid"))
        call_strike = _num(values.get("call_strike"))
        put_strike = _num(values.get("put_strike"))
        rate = 0.0
        q = 0.0
        call_iv = put_iv = None
        if as_of is not None:
            rate = rate_on_or_before(rate_by_date, as_of, default=0.0)
            q = float(dividend_yield(ticker, as_of))
        if as_of is not None and dte is not None:
            time_years = max(dte, 1.0) / 365.0
            call_iv = _side_iv(
                call_mid, spot, call_strike, time_years, "call", rate, q
            )
            put_iv = _side_iv(
                put_mid, spot, put_strike, time_years, "put", rate, q
            )
        solved = [iv for iv in (call_iv, put_iv) if iv is not None]
        atm_iv = float(sum(solved) / len(solved)) if solved else float("nan")
        payload = dict(values)
        payload["as_of_date"] = as_of.isoformat() if as_of is not None else payload.get("as_of_date")
        payload["ticker"] = ticker
        payload["atm_iv_r0q0"] = payload.get("atm_iv")
        payload["call_iv_r0q0"] = payload.get("call_iv")
        payload["put_iv_r0q0"] = payload.get("put_iv")
        payload["atm_iv"] = atm_iv
        payload["call_iv"] = call_iv
        payload["put_iv"] = put_iv
        payload["rate"] = rate
        payload["dividend_yield"] = q
        payload["iv_pricing"] = "dtb3_ttm"
        rows.append(payload)
        n_repriced += 1
    out = pd.DataFrame.from_records(rows)
    return _column_order(out, list(frame.columns)), n_repriced, n_already_priced


def _column_order(frame: pd.DataFrame, original: list[str]) -> pd.DataFrame:
    preferred = [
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
        "atm_iv_r0q0",
        "call_iv_r0q0",
        "put_iv_r0q0",
        "rate",
        "dividend_yield",
        "iv_pricing",
    ]
    rest = [c for c in original if c not in preferred and c in frame.columns]
    ordered = [c for c in preferred if c in frame.columns] + rest
    return frame.loc[:, ordered]


def _print_changes(label: str, frame: pd.DataFrame) -> None:
    if frame.empty or "atm_iv" not in frame.columns:
        print(f"[reprice] {label}: no rows")
        return
    work = frame.copy()
    work["_old"] = pd.to_numeric(work["atm_iv_r0q0"], errors="coerce")
    work["_new"] = pd.to_numeric(work["atm_iv"], errors="coerce")
    work["_delta"] = work["_new"] - work["_old"]
    for ticker, group in work.groupby(work["ticker"].astype(str), sort=True):
        delta = group["_delta"].dropna()
        n = int(len(delta))
        if n == 0:
            print(
                f"[reprice] {label} {ticker}: mean atm_iv change=n/a "
                f"max atm_iv change=n/a (n=0)"
            )
            continue
        mean = float(delta.mean())
        maximum = float(delta.max())
        max_abs = float(delta.abs().max())
        print(
            f"[reprice] {label} {ticker}: mean atm_iv change={mean:+.6f} "
            f"max atm_iv change={maximum:+.6f} "
            f"max |atm_iv change|={max_abs:.6f} (n={n})"
        )


def _window(frames: Iterable[pd.DataFrame]) -> tuple[date, date]:
    days: list[date] = []
    for frame in frames:
        for value in frame["as_of_date"]:
            day = _as_date(value)
            if day is not None:
                days.append(day)
    if not days:
        raise RuntimeError("no as_of_date values to price")
    return min(days) - timedelta(days=10), max(days)


def reprice_files(paths: list[Path]) -> int:
    """Reprice ``paths``. Returns 0 on success, 1 when nothing is written."""
    if not paths:
        print("[reprice] no IV CSVs to reprice", file=sys.stderr)
        return 1
    loaded: list[tuple[Path, pd.DataFrame]] = []
    for path in paths:
        if not path.is_file():
            print(f"[reprice] missing file: {path}", file=sys.stderr)
            return 1
        frame = pd.read_csv(path)
        missing = REQUIRED - set(frame.columns)
        if missing:
            print(
                f"[reprice] skip {path.name}: missing {', '.join(sorted(missing))}"
            )
            continue
        loaded.append((path, frame))
    if not loaded:
        print("[reprice] no CSV had mid and strike columns; nothing written", file=sys.stderr)
        return 1
    try:
        start, end = _window(frame for _, frame in loaded)
    except RuntimeError as exc:
        print(f"[reprice] {exc}", file=sys.stderr)
        print("[reprice] wrote nothing", file=sys.stderr)
        return 1
    try:
        rates = fetch_dtb3_rate_by_date(start, end)
    except Exception as exc:  # noqa: BLE001
        print(f"[reprice] FRED unavailable: {exc}", file=sys.stderr)
        print("[reprice] wrote nothing", file=sys.stderr)
        return 1
    if not rates:
        print("[reprice] FRED returned no DTB3 observations; wrote nothing", file=sys.stderr)
        return 1
    # Price every frame before opening an output, so a later failure cannot
    # leave a partial sibling behind.
    ready: list[tuple[Path, pd.DataFrame, int, int]] = []
    for path, frame in loaded:
        out, n_repriced, n_already_priced = reprice_frame(
            frame, rates, trailing_dividend_yield
        )
        ready.append((path, out, n_repriced, n_already_priced))
    for path, out, n_repriced, n_already_priced in ready:
        dest = repriced_path(path)
        if dest.resolve() == path.resolve():
            print(f"[reprice] refuse to overwrite {path}", file=sys.stderr)
            return 1
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f".{dest.name}.tmp")
        out.to_csv(tmp, index=False)
        tmp.replace(dest)
        print(
            f"[reprice] {path.name}: repriced={n_repriced} "
            f"already_priced={n_already_priced}"
        )
        print(f"[reprice] wrote {len(out)} rows → {dest}")
        _print_changes(path.name, out)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help=(
            "CSVs to reprice. Default: databento and ThetaData artifacts "
            f"under {DEFAULT_DIR}"
        ),
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    paths = list(args.paths)
    if not paths:
        paths = discover_iv_csvs(DEFAULT_DIR)
    return reprice_files(paths)


if __name__ == "__main__":
    raise SystemExit(main())
