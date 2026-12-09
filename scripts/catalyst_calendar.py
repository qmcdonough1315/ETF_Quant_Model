#!/usr/bin/env python3
"""List supply-shock catalysts that were already known on an as-of date.

A row is known when its announced_date is on or before --asof. A later version
replaces an earlier one only once that later version is itself known, so a
deadline that was extended with a few days' notice still shows the old date
until the extension was announced.

Reads data/supply_shock/catalysts.csv. Does not call Supabase or a market-data
vendor. Pass --csv to point at another file (tests use tests/fixtures/).
Held rows are omitted unless --include-held.
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config

DEFAULT_CSV = ROOT / "data" / "supply_shock" / "catalysts.csv"

COLUMNS = (
    "catalyst_id",
    "version",
    "kind",
    "title",
    "effective_date",
    "announced_date",
    "status",
    "superseded_by",
    "n_extensions",
    "notice_days",
    "linked_etfs",
    "linked_names",
    "source_path",
    "outcome",
)

KINDS = frozenset({"statutory_regulatory", "corporate_macro"})
STATUSES = frozenset({"active", "superseded", "held", "extended", "cancelled"})
# Open until a known successor replaces them. held/cancelled are not upcoming.
OPEN_STATUSES = frozenset({"active", "extended"})

OUTPUT_COLUMNS = (
    "asof",
    "catalyst_id",
    "version",
    "kind",
    "effective_date",
    "days_to_catalyst",
    "bucket",
    "n_extensions",
    "notice_days",
    "linked_etfs",
    "linked_names",
    "recorded_status",
    "title",
    "outcome",
)


@dataclass(frozen=True)
class Catalyst:
    catalyst_id: str
    version: int
    kind: str
    title: str
    effective_date: date
    announced_date: date | None
    status: str
    superseded_by: tuple[str, int] | None
    n_extensions: int | None
    notice_days: int | None
    linked_etfs: tuple[str, ...]
    linked_names: tuple[str, ...]
    source_path: str
    outcome: str


@dataclass(frozen=True)
class CatalystListing:
    catalyst_id: str
    version: int
    kind: str
    title: str
    effective_date: date
    announced_date: date
    recorded_status: str
    n_extensions: int | None
    notice_days: int | None
    days_to_catalyst: int
    bucket: str
    linked_etfs: tuple[str, ...]
    linked_names: tuple[str, ...]
    outcome: str


def etf_universe() -> frozenset[str]:
    return frozenset(
        ticker for tickers in config.ETF_CATEGORIES.values() for ticker in tickers
    )


def bucket_for_days(days: int) -> str:
    """Days from the as-of date to effective_date. Overdue dates fall in <=30."""
    if days <= 30:
        return "<=30"
    if days <= 90:
        return "31-90"
    if days <= 365:
        return "91-365"
    return ">365"


def _parse_date(value: str, field: str, where: str) -> date | None:
    text = value.strip()
    if not text:
        return None
    if len(text) != 10 or text[4] != "-" or text[7] != "-":
        raise ValueError(f"{where}: {field} must be YYYY-MM-DD, got {value!r}")
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"{where}: {field} must be YYYY-MM-DD, got {value!r}") from exc


def _parse_optional_int(value: str, field: str, where: str) -> int | None:
    text = value.strip()
    if not text:
        return None
    if not text.isdigit():
        raise ValueError(f"{where}: {field} must be a non-negative integer, got {value!r}")
    return int(text)


def _parse_superseded_by(value: str, where: str) -> tuple[str, int] | None:
    text = value.strip()
    if not text:
        return None
    catalyst_id, sep, version = text.partition(":")
    if not sep or not catalyst_id or not version.isdigit() or int(version) < 1:
        raise ValueError(
            f"{where}: superseded_by must be catalyst_id:version, got {value!r}"
        )
    return catalyst_id, int(version)


def _split_list(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split(";") if part.strip())


def load_catalysts(path: Path, *, universe: frozenset[str] | None = None) -> list[Catalyst]:
    """Load a catalyst calendar. linked_etfs must belong to config.ETF_CATEGORIES."""
    allowed = etf_universe() if universe is None else universe
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: missing header")
        header = tuple(name.strip() for name in reader.fieldnames)
        if header != COLUMNS:
            raise ValueError(f"{path}: columns must be {','.join(COLUMNS)}")
        rows: list[Catalyst] = []
        seen: set[tuple[str, int]] = set()
        for line_no, raw in enumerate(reader, start=2):
            catalyst_id = (raw.get("catalyst_id") or "").strip()
            where = f"{path}:{line_no} ({catalyst_id or 'row'})"
            if not catalyst_id or any(ch.isspace() for ch in catalyst_id):
                raise ValueError(f"{where}: catalyst_id must be a single token")
            version_text = (raw.get("version") or "").strip()
            if not version_text.isdigit() or int(version_text) < 1:
                raise ValueError(f"{where}: version must be a positive integer")
            version = int(version_text)
            key = (catalyst_id, version)
            if key in seen:
                raise ValueError(f"{where}: duplicate catalyst_id/version")
            seen.add(key)
            kind = (raw.get("kind") or "").strip()
            if kind not in KINDS:
                raise ValueError(f"{where}: kind must be one of {sorted(KINDS)}")
            status = (raw.get("status") or "").strip()
            if status not in STATUSES:
                raise ValueError(f"{where}: status must be one of {sorted(STATUSES)}")
            effective = _parse_date(raw.get("effective_date") or "", "effective_date", where)
            if effective is None:
                raise ValueError(f"{where}: effective_date is required")
            announced = _parse_date(raw.get("announced_date") or "", "announced_date", where)
            linked_etfs = _split_list(raw.get("linked_etfs") or "")
            unknown = [ticker for ticker in linked_etfs if ticker not in allowed]
            if unknown:
                raise ValueError(
                    f"{where}: linked_etfs not in ETF_CATEGORIES: {', '.join(unknown)}"
                )
            rows.append(
                Catalyst(
                    catalyst_id=catalyst_id,
                    version=version,
                    kind=kind,
                    title=(raw.get("title") or "").strip(),
                    effective_date=effective,
                    announced_date=announced,
                    status=status,
                    superseded_by=_parse_superseded_by(raw.get("superseded_by") or "", where),
                    n_extensions=_parse_optional_int(
                        raw.get("n_extensions") or "", "n_extensions", where
                    ),
                    notice_days=_parse_optional_int(
                        raw.get("notice_days") or "", "notice_days", where
                    ),
                    linked_etfs=linked_etfs,
                    linked_names=_split_list(raw.get("linked_names") or ""),
                    source_path=(raw.get("source_path") or "").strip(),
                    outcome=(raw.get("outcome") or "").strip(),
                )
            )
    return rows


def _is_known(row: Catalyst, asof: date) -> bool:
    return row.announced_date is not None and row.announced_date <= asof


def active_catalysts(
    rows: list[Catalyst], asof: date, *, include_held: bool = False
) -> list[CatalystListing]:
    """Catalysts in force on asof: announced by then, and not yet replaced or closed.

    Supersede rule: a row marked superseded (or an older version of the same
    catalyst) stays in force until the successor row's announced_date is on or
    before asof. held rows are listed only when include_held is true. cancelled
    rows are never listed.
    """
    if not isinstance(asof, date):
        raise TypeError("asof must be a datetime.date")
    by_key = {(row.catalyst_id, row.version): row for row in rows}
    known_keys = {key for key, row in by_key.items() if _is_known(row, asof)}
    versions_by_id: dict[str, list[int]] = {}
    for catalyst_id, version in by_key:
        versions_by_id.setdefault(catalyst_id, []).append(version)

    def successor_is_pending(row: Catalyst) -> bool:
        """True when a replacement exists in the file but was not yet announced."""
        if row.superseded_by is not None and row.superseded_by in by_key:
            return row.superseded_by not in known_keys
        return any(
            version > row.version and (row.catalyst_id, version) not in known_keys
            for version in versions_by_id.get(row.catalyst_id, [])
        )

    def replaced_by_known_successor(row: Catalyst) -> bool:
        if row.superseded_by is not None and row.superseded_by in known_keys:
            return True
        return any(
            version > row.version and (row.catalyst_id, version) in known_keys
            for version in versions_by_id.get(row.catalyst_id, [])
        )

    listings: list[CatalystListing] = []
    for row in rows:
        if not _is_known(row, asof):
            continue
        if row.status == "cancelled":
            continue
        if row.status == "held":
            if not include_held:
                continue
        else:
            if replaced_by_known_successor(row):
                continue
            if row.status == "superseded" and not successor_is_pending(row):
                continue
            if row.status not in OPEN_STATUSES and row.status != "superseded":
                continue
        announced = row.announced_date
        if announced is None:
            continue
        days = (row.effective_date - asof).days
        listings.append(
            CatalystListing(
                catalyst_id=row.catalyst_id,
                version=row.version,
                kind=row.kind,
                title=row.title,
                effective_date=row.effective_date,
                announced_date=announced,
                recorded_status=row.status,
                n_extensions=row.n_extensions,
                notice_days=row.notice_days,
                days_to_catalyst=days,
                bucket=bucket_for_days(days),
                linked_etfs=row.linked_etfs,
                linked_names=row.linked_names,
                outcome=row.outcome,
            )
        )
    listings.sort(key=lambda item: (item.effective_date, item.catalyst_id, item.version))
    return listings


def format_listings(listings: list[CatalystListing], asof: date) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(OUTPUT_COLUMNS)
    for item in listings:
        writer.writerow(
            [
                asof.isoformat(),
                item.catalyst_id,
                item.version,
                item.kind,
                item.effective_date.isoformat(),
                item.days_to_catalyst,
                item.bucket,
                "" if item.n_extensions is None else item.n_extensions,
                "" if item.notice_days is None else item.notice_days,
                ";".join(item.linked_etfs),
                ";".join(item.linked_names),
                item.recorded_status,
                item.title,
                item.outcome,
            ]
        )
    return buffer.getvalue()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--asof",
        required=True,
        type=date.fromisoformat,
        help="List catalysts announced on or before this date (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV,
        help=f"Catalyst file (default: {DEFAULT_CSV})",
    )
    parser.add_argument(
        "--include-held",
        action="store_true",
        help="Include rows with status held (hidden by default)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    rows = load_catalysts(args.csv)
    listings = active_catalysts(rows, args.asof, include_held=args.include_held)
    sys.stdout.write(format_listings(listings, args.asof))


if __name__ == "__main__":
    main()
