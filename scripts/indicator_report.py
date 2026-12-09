#!/usr/bin/env python3
"""Inventory and shortage indicator quotes (non-price S6 prints).

Reads data/supply_shock/indicator_quotes.csv and prints, per bottleneck and
metric, the latest quote and the change versus the previous quote when one
exists. Uses direction_good (lower|higher) to flag tightening or easing.
Links bottlenecks by name only; does not add an exposure pipeline.

Pass --csv to point at another file. Tests use synthetic rows.
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_CSV = ROOT / "data" / "supply_shock" / "indicator_quotes.csv"

COLUMNS = (
    "date",
    "bottleneck",
    "metric",
    "value_low",
    "value_high",
    "unit",
    "direction_good",
    "source",
    "source_path",
    "confidence",
)

DIRECTION_GOOD = frozenset({"lower", "higher"})
CONFIDENCE = frozenset({"high", "medium", "low"})

REPORT_COLUMNS = (
    "bottleneck",
    "metric",
    "date",
    "value_low",
    "value_high",
    "midpoint",
    "unit",
    "direction_good",
    "change_vs_prior",
    "flag",
    "source",
    "confidence",
)


@dataclass(frozen=True)
class IndicatorQuote:
    quoted_on: date
    bottleneck: str
    metric: str
    value_low: float
    value_high: float
    unit: str
    direction_good: str
    source: str
    source_path: str
    confidence: str

    @property
    def midpoint(self) -> float:
        return (self.value_low + self.value_high) / 2.0


@dataclass(frozen=True)
class IndicatorSnapshot:
    quote: IndicatorQuote
    prior: IndicatorQuote | None
    change_vs_prior: float | None
    flag: str


def _parse_date(value: str, field: str, where: str) -> date:
    text = value.strip()
    if not text:
        raise ValueError(f"{where}: {field} is required")
    if len(text) != 10 or text[4] != "-" or text[7] != "-":
        raise ValueError(f"{where}: {field} must be YYYY-MM-DD, got {value!r}")
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"{where}: {field} must be YYYY-MM-DD, got {value!r}") from exc


def _parse_number(value: str, field: str, where: str) -> float:
    text = value.strip()
    if not text:
        raise ValueError(f"{where}: {field} is required")
    try:
        number = float(text)
    except ValueError as exc:
        raise ValueError(f"{where}: {field} must be a number, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{where}: {field} must be finite, got {value!r}")
    return number


def _required(value: str, field: str, where: str) -> str:
    text = value.strip()
    if not text:
        raise ValueError(f"{where}: {field} is required")
    return text


def load_indicator_quotes(path: Path) -> list[IndicatorQuote]:
    """Load indicator quotes. Dates are required on every row."""
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: missing header")
        header = tuple(name.strip() for name in reader.fieldnames)
        if header != COLUMNS:
            raise ValueError(f"{path}: columns must be {','.join(COLUMNS)}")
        rows: list[IndicatorQuote] = []
        seen: set[tuple[date, str, str, str]] = set()
        for line_no, raw in enumerate(reader, start=2):
            bottleneck = (raw.get("bottleneck") or "").strip()
            where = f"{path}:{line_no} ({bottleneck or 'row'})"
            bottleneck = _required(raw.get("bottleneck") or "", "bottleneck", where)
            metric = _required(raw.get("metric") or "", "metric", where)
            quoted_on = _parse_date(raw.get("date") or "", "date", where)
            unit = _required(raw.get("unit") or "", "unit", where)
            direction = _required(raw.get("direction_good") or "", "direction_good", where)
            if direction not in DIRECTION_GOOD:
                raise ValueError(
                    f"{where}: direction_good must be one of {sorted(DIRECTION_GOOD)}"
                )
            confidence = _required(raw.get("confidence") or "", "confidence", where)
            if confidence not in CONFIDENCE:
                raise ValueError(
                    f"{where}: confidence must be one of {sorted(CONFIDENCE)}"
                )
            value_low = _parse_number(raw.get("value_low") or "", "value_low", where)
            value_high = _parse_number(raw.get("value_high") or "", "value_high", where)
            if value_low > value_high:
                raise ValueError(f"{where}: value_low must be <= value_high")
            key = (quoted_on, bottleneck, metric, unit)
            if key in seen:
                raise ValueError(f"{where}: duplicate date/bottleneck/metric/unit")
            seen.add(key)
            rows.append(
                IndicatorQuote(
                    quoted_on=quoted_on,
                    bottleneck=bottleneck,
                    metric=metric,
                    value_low=value_low,
                    value_high=value_high,
                    unit=unit,
                    direction_good=direction,
                    source=_required(raw.get("source") or "", "source", where),
                    source_path=_required(raw.get("source_path") or "", "source_path", where),
                    confidence=confidence,
                )
            )
    return rows


def _flag(direction_good: str, change: float | None) -> str:
    if change is None or change == 0:
        return ""
    if direction_good == "lower":
        return "tightening" if change > 0 else "easing"
    return "tightening" if change < 0 else "easing"


def latest_snapshots(rows: list[IndicatorQuote]) -> list[IndicatorSnapshot]:
    """One snapshot per bottleneck/metric: latest quote vs prior quote."""
    by_key: dict[tuple[str, str], list[IndicatorQuote]] = {}
    for row in rows:
        by_key.setdefault((row.bottleneck, row.metric), []).append(row)
    snapshots: list[IndicatorSnapshot] = []
    for key in sorted(by_key):
        series = sorted(by_key[key], key=lambda item: item.quoted_on)
        latest = series[-1]
        prior = series[-2] if len(series) > 1 else None
        change = None if prior is None else latest.midpoint - prior.midpoint
        snapshots.append(
            IndicatorSnapshot(
                quote=latest,
                prior=prior,
                change_vs_prior=change,
                flag=_flag(latest.direction_good, change),
            )
        )
    return snapshots


def _format_number(value: float) -> str:
    if math.isfinite(value) and value == math.trunc(value) and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.12g}"


def format_report(snapshots: list[IndicatorSnapshot]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(REPORT_COLUMNS)
    for item in snapshots:
        quote = item.quote
        writer.writerow(
            [
                quote.bottleneck,
                quote.metric,
                quote.quoted_on.isoformat(),
                _format_number(quote.value_low),
                _format_number(quote.value_high),
                _format_number(quote.midpoint),
                quote.unit,
                quote.direction_good,
                ""
                if item.change_vs_prior is None
                else _format_number(item.change_vs_prior),
                item.flag,
                quote.source,
                quote.confidence,
            ]
        )
    return buffer.getvalue()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV,
        help=f"Indicator file (default: {DEFAULT_CSV})",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    rows = load_indicator_quotes(args.csv)
    sys.stdout.write(format_report(latest_snapshots(rows)))


if __name__ == "__main__":
    main()
