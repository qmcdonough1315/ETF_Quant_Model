#!/usr/bin/env python3
"""Report-only history of Marky's scored calls.

``watchlist.md`` keeps one row per thesis, so last week's status is overwritten.
Each weekly report still has that week's scorecard. This script reads every
``YYYY-MM-DD.md`` in the reports directory, writes one history row per
``(thesis_id, scored_on)``, and builds a label book from the watchlist.

Status ordinals, taken from the first clause of the status cell:

  working = 1, too early = 0, open = 0, not working = -1, falsified = -2

"Not falsified" is a qualifier, not a falsified score. A slash keeps the first
status, so "Not working / too early" is not working.

Long and short legs come from the watchlist instrument cell: semicolons
separate pairs, "vs" separates the long side from the short side, and commas
and slashes separate names. Only priceable symbols are stored as legs. The
raw instrument cell is kept beside them.

Forward excess return versus VOO is the equal-weight long return, minus the
equal-weight short return when the thesis has shorts, minus VOO. Non-US legs
are converted to USD via yfinance FX pairs (``JPYUSD=X`` and the like) unless
``--local-currency`` is set. When any declared leg has no price at a horizon,
that excess cell stays blank and ``partial`` is set instead of averaging the
rest. Instrument cells that mention bonds or senior debt keep only ETF bond
proxies as legs; dropped names land in ``unpriced_legs``. The clock starts at
the first close strictly after the thesis was opened. The 4, 13, and 26 week
marks are that session plus that many weeks. A cell is blank when that date is
after ``--as-of``, or when no close has printed on or after it yet.

``--roll T6:2027-01-27`` closes T6 on its original horizon and opens T6r1 with
the same entry and the new horizon. Score history stays on T6. It is not copied
onto the new id.

The script writes CSV files and prints a short summary. It does not call
Supabase or Databento. Yahoo is used only for the forward returns, and
``--no-prices`` skips that download.

  PYTHONPATH=. python scripts/marky_labels.py --no-prices --as-of 2026-11-30
  PYTHONPATH=. python scripts/marky_labels.py --roll T6:2027-01-27 \\
      --reports tests/fixtures/marky_weekly \\
      --watchlist tests/fixtures/watchlist-scored-2026-11-29.md
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import re
import sys
from dataclasses import dataclass, replace
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from scripts.credit_confirm_report import (  # noqa: E402
    _prepare_prices,
    fetch_prices as fetch_closes,
)

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_REPORTS = Path("/workspace/markets/weekly")
DEFAULT_WATCHLIST = Path("/workspace/markets/watchlist.md")
DEFAULT_HISTORY = ROOT / "data" / "supply_shock" / "marky_status_history.csv"
DEFAULT_LABELS = ROOT / "data" / "supply_shock" / "marky_labels.csv"

HISTORY_COLUMNS = (
    "thesis_id",
    "scored_on",
    "status_raw",
    "status_ordinal",
    "note",
)
LABEL_COLUMNS = (
    "thesis_id",
    "linked_to",
    "opened",
    "closed_on",
    "horizon_end",
    "instruments",
    "long_legs",
    "short_legs",
    "unpriced_legs",
    "entry",
    "entry_session",
    "excess_4w",
    "excess_13w",
    "excess_26w",
    "partial",
)

# Weeks from the entry session. Blank until that many weeks have elapsed.
HORIZONS = (("excess_4w", 4), ("excess_13w", 13), ("excess_26w", 26))
BENCHMARK = "VOO"

# Yahoo equity suffixes → local currency. No suffix means USD.
_SUFFIX_CURRENCY = (
    (".TW", "TWD"),
    (".KS", "KRW"),
    (".TO", "CAD"),
    (".AX", "AUD"),
    (".DE", "EUR"),
    (".T", "JPY"),
)

# Bond / senior instrument cells keep only these ETF proxies as priceable legs.
BOND_ETF_PROXIES = frozenset({"LQD", "HYG", "IEF", "TLT", "SHY"})
_BOND_INSTRUMENT_RE = re.compile(r"\b(bonds|senior)\b", re.IGNORECASE)

# A date a couple of weeks before the open is still "this" year (the cliff
# can pass between the open and the next score). Anything earlier is next year.
HORIZON_GRACE_DAYS = 14

_MONTHS = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}
_HORIZON_RE = re.compile(
    r"\b(\d{1,2})\s+"
    r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?"
    r"(?:\s+(20\d{2}))?\b",
    re.IGNORECASE,
)
_ISO_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
_THESIS_ID_RE = re.compile(r"T\d+(?:r\d+)?")
_THESIS_CELL_RE = re.compile(r"^(T\d+(?:r\d+)?)\s*:\s*(.*)$")
_TICKER_RE = re.compile(r"^(?:[A-Z]{1,5}(?:\.[A-Z]{1,2})?|\d{4,6}\.[A-Z]{1,2})$")
_PRICE_RE = re.compile(
    r"(?P<name>[A-Z][A-Za-z0-9.]*?(?:\s+[A-Za-z][A-Za-z0-9.]*){0,2})\s+"
    r"(?:NT\$|C\$|A\$|€|\$|¥|₩)"
    r"(?P<px>\d[\d,]*(?:\.\d+)?)"
)

# Words that survive the comma / vs split but are not Yahoo symbols.
_NOT_TICKERS = frozenset(
    {
        "UST",
        "USD",
        "BONDS",
        "BOND",
        "LONG",
        "SHORT",
        "ETF",
        "AND",
        "THE",
        "VS",
        "RELATIVE",
        "EQUAL",
        "WEIGHT",
        "AI",
        "CDS",
        "OAS",
        "FOB",
    }
)
# Names in the entry-context cell that are not the Yahoo symbol.
_ALIASES = {
    "VNP": "VNP.TO",
    "ENR": "ENR.DE",
    "LYC": "LYC.AX",
    "IBIDEN": "4062.T",
    "UNIMICRON": "3037.TW",
    "KINSUS": "3189.TW",
    "SK HYNIX": "000660.KS",
    "HYNIX": "000660.KS",
}


@dataclass(frozen=True)
class StatusRow:
    thesis_id: str
    scored_on: date
    status_raw: str
    status_ordinal: int
    note: str
    thesis_name: str = ""


@dataclass(frozen=True)
class WatchItem:
    thesis_id: str
    opened: date | None
    thesis_name: str
    instruments: str
    entry_context: str
    long_legs: tuple[str, ...]
    short_legs: tuple[str, ...]
    entry: str
    unpriced_legs: tuple[str, ...] = ()


@dataclass(frozen=True)
class Label:
    thesis_id: str
    linked_to: str
    opened: date | None
    closed_on: date | None
    horizon_end: date | None
    instruments: str
    long_legs: tuple[str, ...]
    short_legs: tuple[str, ...]
    entry: str
    entry_session: date | None = None
    excess_4w: float | None = None
    excess_13w: float | None = None
    excess_26w: float | None = None
    unpriced_legs: tuple[str, ...] = ()
    partial: bool = False


def status_ordinal(status_raw: str) -> int:
    """Map a scorecard status cell onto working / too early / not working / falsified."""
    text = status_raw.lower()
    text = text.replace("not falsified", "")
    if "falsified" in text:
        return -2
    primary = text.split("/", 1)[0]
    primary = re.sub(r"\([^)]*\)", "", primary).strip()
    if primary == "open" or primary.startswith("open "):
        return 0
    if "not working" in primary:
        return -1
    if "too early" in primary:
        return 0
    if "working" in primary:
        return 1
    raise ValueError(f"unrecognized status: {status_raw!r}")


def _clean(value: str) -> str:
    value = value.replace("**", "")
    return re.sub(r"\s+", " ", value).strip()


def _split_row(line: str) -> list[str]:
    stripped = line.strip()
    if not stripped.startswith("|"):
        return []
    return [cell.strip() for cell in stripped.strip("|").split("|")]


def _is_separator(cells: list[str]) -> bool:
    if not cells:
        return False
    return all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in cells)


def _header_map(cells: list[str]) -> dict[str, int]:
    return {_clean(cell).lower(): index for index, cell in enumerate(cells)}


_NOTE_COLUMNS = frozenset({"reason", "result", "move vs entry"})


def _thesis_column(headers: dict[str, int]) -> int | None:
    if "#" in headers:
        return headers["#"]
    for name, index in headers.items():
        if name.startswith("thesis"):
            return index
    return None


def _is_scorecard_header(cells: list[str]) -> bool:
    if not cells:
        return False
    headers = _header_map(cells)
    if "status" not in headers:
        return False
    if _thesis_column(headers) is None:
        return False
    for name in headers:
        if name in _NOTE_COLUMNS or name in {"#", "status"}:
            continue
        if name.startswith("thesis"):
            continue
        raise ValueError(f"unknown scorecard column: {name!r} in {cells!r}")
    return True


def _cell(cells: list[str], index: int | None) -> str:
    if index is None or index >= len(cells):
        return ""
    return _clean(cells[index])


def _scorecard_note(columns: dict[str, int], body: list[str]) -> str:
    parts: list[str] = []
    for name in ("reason", "result", "move vs entry"):
        index = columns.get(name)
        if index is None:
            continue
        text = _cell(body, index)
        if text:
            parts.append(text)
    return " | ".join(parts)


def _parse_thesis_cell(cell: str) -> tuple[str, str]:
    match = _THESIS_CELL_RE.match(cell)
    if match is not None:
        return match.group(1), match.group(2).strip()
    if _THESIS_ID_RE.fullmatch(cell):
        return cell, ""
    raise ValueError(f"thesis cell must start with an id: {cell!r}")


def parse_scorecard_text(text: str, scored_on: date, source: str = "") -> list[StatusRow]:
    """Scorecard rows from one weekly report. ``scored_on`` is the file date."""
    where = source or scored_on.isoformat()
    rows: list[StatusRow] = []
    seen: set[str] = set()
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        cells = _split_row(lines[index])
        if not cells or not _is_scorecard_header(cells):
            index += 1
            continue
        columns = _header_map(cells)
        id_idx = _thesis_column(columns)
        assert id_idx is not None
        status_idx = columns["status"]
        thesis_name_idx = columns.get("thesis")
        if thesis_name_idx == id_idx:
            thesis_name_idx = None
        index += 1
        while index < len(lines):
            body = _split_row(lines[index])
            if not body:
                break
            index += 1
            if _is_separator(body):
                continue
            try:
                thesis_id, thesis_name = _parse_thesis_cell(_cell(body, id_idx))
            except ValueError:
                continue
            if thesis_id in seen:
                raise ValueError(f"{where}: duplicate score for {thesis_id}")
            seen.add(thesis_id)
            status_raw = _cell(body, status_idx)
            if not status_raw:
                raise ValueError(f"{where}: {thesis_id} has an empty status")
            named = _cell(body, thesis_name_idx) if thesis_name_idx is not None else ""
            rows.append(
                StatusRow(
                    thesis_id=thesis_id,
                    scored_on=scored_on,
                    status_raw=status_raw,
                    status_ordinal=status_ordinal(status_raw),
                    note=_scorecard_note(columns, body),
                    thesis_name=named or thesis_name,
                )
            )
        # A report can have another scorecard later. Keep scanning.
    return rows


def _report_date(path: Path) -> date | None:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", path.stem):
        return None
    try:
        return date.fromisoformat(path.stem)
    except ValueError:
        return None


def parse_scorecards(reports_dir: Path) -> list[StatusRow]:
    """Every scorecard row under ``reports_dir`` (files named YYYY-MM-DD.md)."""
    directory = Path(reports_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"reports directory not found: {directory}")
    rows: list[StatusRow] = []
    seen: set[tuple[str, date]] = set()
    paths = sorted(path for path in directory.glob("*.md") if _report_date(path) is not None)
    for path in paths:
        scored_on = _report_date(path)
        assert scored_on is not None
        text = path.read_text(encoding="utf-8")
        file_rows = parse_scorecard_text(text, scored_on, str(path))
        if "scorecard" in text.lower() and not file_rows:
            raise ValueError(f"{path}: scorecard section yielded zero rows")
        for row in file_rows:
            key = (row.thesis_id, row.scored_on)
            if key in seen:
                raise ValueError(f"duplicate score for {row.thesis_id} on {row.scored_on}")
            seen.add(key)
            rows.append(row)
    rows.sort(key=lambda row: (row.scored_on, _thesis_sort_key(row.thesis_id)))
    return rows


def _thesis_sort_key(thesis_id: str) -> tuple[int, int, str]:
    match = re.fullmatch(r"T(\d+)(?:r(\d+))?", thesis_id)
    if match is None:
        return (10**6, 0, thesis_id)
    return (int(match.group(1)), int(match.group(2) or 0), thesis_id)


def split_legs(instruments: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Priceable long and short symbols from an instrument cell.

    Semicolons separate pairs. ``vs`` splits a pair into long and short.
    Commas and slashes split names on one side. Parenthetical notes are dropped.
    Bond / senior cells keep only ``BOND_ETF_PROXIES``; use ``split_legs_with_unpriced``
    when the dropped names are needed.
    """
    longs, shorts, _unpriced = split_legs_with_unpriced(instruments)
    return longs, shorts


def split_legs_with_unpriced(
    instruments: str,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Like ``split_legs``, plus names dropped by the bond-proxy rule."""
    text = re.sub(r"\([^)]*\)", " ", instruments)
    longs: list[str] = []
    shorts: list[str] = []
    for clause in text.split(";"):
        clause = clause.strip()
        if not clause:
            continue
        sides = re.split(r"\bvs\.?\b", clause, flags=re.IGNORECASE)
        if len(sides) == 1:
            longs.extend(_tickers(sides[0]))
        else:
            longs.extend(_tickers(sides[0]))
            for side in sides[1:]:
                shorts.extend(_tickers(side))
    longs_u = _unique(longs)
    shorts_u = _unique(shorts)
    if not _BOND_INSTRUMENT_RE.search(instruments):
        return tuple(longs_u), tuple(shorts_u), ()
    kept_long: list[str] = []
    kept_short: list[str] = []
    dropped: list[str] = []
    for ticker in longs_u:
        if ticker in BOND_ETF_PROXIES:
            kept_long.append(ticker)
        else:
            dropped.append(ticker)
    for ticker in shorts_u:
        if ticker in BOND_ETF_PROXIES:
            kept_short.append(ticker)
        else:
            dropped.append(ticker)
    return tuple(kept_long), tuple(kept_short), tuple(_unique(dropped))


def _tickers(chunk: str) -> list[str]:
    found: list[str] = []
    for piece in chunk.split(","):
        for token in piece.replace("/", " ").split():
            symbol = token.strip(" .").upper()
            if not symbol or symbol in _NOT_TICKERS:
                continue
            if _TICKER_RE.fullmatch(symbol):
                found.append(symbol)
    return found


def _unique(items: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def currency_for_ticker(ticker: str) -> str:
    """Local currency from a Yahoo equity suffix; bare tickers are USD."""
    upper = ticker.upper()
    for suffix, currency in _SUFFIX_CURRENCY:
        if upper.endswith(suffix):
            return currency
    return "USD"


def fx_pair(currency: str) -> str | None:
    """yfinance FX ticker that converts one unit of ``currency`` into USD."""
    if currency == "USD":
        return None
    return f"{currency}USD=X"


def fetch_fx_closes(currencies: list[str], start: str) -> pd.DataFrame:
    """Download FX closes for the given ISO currencies.

    Separate from ``credit_confirm_report.fetch_prices`` so that helper's
    signature stays unchanged; this still uses the same downloader under the hood.
    """
    pairs = [pair for currency in _unique(list(currencies)) if (pair := fx_pair(currency))]
    if not pairs:
        return pd.DataFrame()
    return fetch_closes(pairs, start)


def _canonical_ticker(name: str, legs: set[str]) -> str | None:
    key = re.sub(r"\s+", " ", name).strip().upper()
    if key in legs:
        return key
    aliased = _ALIASES.get(key)
    if aliased is not None and aliased in legs:
        return aliased
    return None


def format_price(value: float) -> str:
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    cents = round(value * 100)
    if abs(value * 100 - cents) < 1e-6:
        return f"{cents / 100:.2f}"
    return f"{value:.4f}".rstrip("0").rstrip(".")


def parse_entry_prices(entry_context: str, legs: tuple[str, ...]) -> str:
    """``TICKER=price`` pairs, in leg order, for symbols named in the entry cell."""
    known = set(legs)
    found: dict[str, float] = {}
    for match in _PRICE_RE.finditer(entry_context):
        ticker = _canonical_ticker(match.group("name"), known)
        if ticker is None or ticker in found:
            continue
        found[ticker] = float(match.group("px").replace(",", ""))
    pairs = [f"{ticker}={format_price(found[ticker])}" for ticker in legs if ticker in found]
    return ";".join(pairs)


def parse_horizon_date(text: str, opened: date | None) -> date | None:
    """First explicit day in ``text``. A missing year is inferred from ``opened``."""
    iso = _ISO_RE.search(text)
    if iso is not None:
        return date.fromisoformat(iso.group(1))
    match = _HORIZON_RE.search(text)
    if match is None:
        return None
    day = int(match.group(1))
    month = _MONTHS[match.group(2)[:3].lower()]
    explicit = int(match.group(3)) if match.group(3) else None
    if explicit is not None:
        return date(explicit, month, day)
    if opened is None:
        return None
    candidate = date(opened.year, month, day)
    if candidate < opened - timedelta(days=HORIZON_GRACE_DAYS):
        return date(opened.year + 1, month, day)
    return candidate


def parse_watchlist_text(text: str, source: str = "") -> list[WatchItem]:
    where = source or "watchlist"
    items: list[WatchItem] = []
    seen: set[str] = set()
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        cells = _split_row(lines[index])
        headers = _header_map(cells) if cells else {}
        if "opened" not in headers or "thesis" not in headers:
            index += 1
            continue
        instrument_idx = next(
            (headers[name] for name in headers if name.startswith("instrument")),
            None,
        )
        entry_idx = next((headers[name] for name in headers if name.startswith("entry")), None)
        if instrument_idx is None or entry_idx is None:
            index += 1
            continue
        opened_idx = headers["opened"]
        thesis_idx = headers["thesis"]
        index += 1
        while index < len(lines):
            body = _split_row(lines[index])
            if not body:
                break
            index += 1
            if _is_separator(body):
                continue
            opened_text = _cell(body, opened_idx)
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", opened_text):
                continue
            thesis_cell = _cell(body, thesis_idx)
            match = _THESIS_CELL_RE.match(thesis_cell)
            if match is None:
                raise ValueError(f"{where}: thesis cell must start with an id: {thesis_cell!r}")
            thesis_id = match.group(1)
            if thesis_id in seen:
                raise ValueError(f"{where}: duplicate thesis {thesis_id}")
            seen.add(thesis_id)
            instruments = _cell(body, instrument_idx)
            longs, shorts, unpriced = split_legs_with_unpriced(instruments)
            entry_context = _cell(body, entry_idx)
            items.append(
                WatchItem(
                    thesis_id=thesis_id,
                    opened=date.fromisoformat(opened_text),
                    thesis_name=match.group(2).strip(),
                    instruments=instruments,
                    entry_context=entry_context,
                    long_legs=longs,
                    short_legs=shorts,
                    entry=parse_entry_prices(entry_context, longs + shorts),
                    unpriced_legs=unpriced,
                )
            )
        break
    if not items:
        raise ValueError(f"{where}: no watchlist rows found")
    return items


def parse_watchlist(path: Path) -> list[WatchItem]:
    file = Path(path)
    if not file.is_file():
        raise FileNotFoundError(f"watchlist not found: {file}")
    return parse_watchlist_text(file.read_text(encoding="utf-8"), str(file))


def _horizon_for(item: WatchItem, scores: list[StatusRow]) -> date | None:
    """Original horizon from the earliest scorecard wording, then the watchlist title.

    Later notes can say the cliff moved. Those are not the original date.
    """
    own = [row for row in scores if row.thesis_id == item.thesis_id and row.thesis_name]
    texts: list[str] = []
    if own:
        texts.append(min(own, key=lambda row: row.scored_on).thesis_name)
    if item.thesis_name:
        texts.append(item.thesis_name)
    for text in texts:
        found = parse_horizon_date(text, item.opened)
        if found is not None:
            return found
    return None


def build_labels(scores: list[StatusRow], items: list[WatchItem]) -> list[Label]:
    labels: list[Label] = []
    for item in items:
        labels.append(
            Label(
                thesis_id=item.thesis_id,
                linked_to="",
                opened=item.opened,
                closed_on=None,
                horizon_end=_horizon_for(item, scores),
                instruments=item.instruments,
                long_legs=item.long_legs,
                short_legs=item.short_legs,
                entry=item.entry,
                unpriced_legs=item.unpriced_legs,
            )
        )
    return labels


def _next_roll_id(thesis_id: str, existing: set[str]) -> str:
    match = re.fullmatch(r"(T\d+)(?:r\d+)?", thesis_id)
    if match is None:
        raise ValueError(f"cannot roll {thesis_id!r}; expected an id like T6")
    base = match.group(1)
    number = 1
    while f"{base}r{number}" in existing:
        number += 1
    return f"{base}r{number}"


def apply_roll(labels: list[Label], spec: str) -> list[Label]:
    """Close ``T6`` on its original horizon and open ``T6r1`` with the new end date.

    The child copies the entry, the legs, and the open date. Score rows are not
    part of the label book, so the original calls are not restated under the new id.
    """
    thesis_id, sep, raw_date = spec.partition(":")
    thesis_id = thesis_id.strip()
    if not sep or not thesis_id or not raw_date.strip():
        raise ValueError(f"--roll must be THESIS:YYYY-MM-DD, got {spec!r}")
    try:
        new_horizon = date.fromisoformat(raw_date.strip())
    except ValueError as exc:
        raise ValueError(f"--roll date must be YYYY-MM-DD, got {spec!r}") from exc
    existing = {label.thesis_id for label in labels}
    if thesis_id not in existing:
        raise ValueError(f"--roll {spec}: {thesis_id} is not in the watchlist")
    updated: list[Label] = []
    inserted = False
    for label in labels:
        if label.thesis_id != thesis_id:
            updated.append(label)
            continue
        if label.closed_on is not None:
            raise ValueError(f"{thesis_id} is already closed on {label.closed_on}")
        if label.horizon_end is None:
            raise ValueError(f"{thesis_id} has no original horizon date to close on")
        if new_horizon <= label.horizon_end:
            raise ValueError(
                f"{thesis_id} horizon {new_horizon} is not after {label.horizon_end}"
            )
        child_id = _next_roll_id(thesis_id, existing)
        closed = replace(label, closed_on=label.horizon_end)
        child = Label(
            thesis_id=child_id,
            linked_to=thesis_id,
            opened=label.opened,
            closed_on=None,
            horizon_end=new_horizon,
            instruments=label.instruments,
            long_legs=label.long_legs,
            short_legs=label.short_legs,
            entry=label.entry,
            entry_session=label.entry_session,
            excess_4w=label.excess_4w,
            excess_13w=label.excess_13w,
            excess_26w=label.excess_26w,
            unpriced_legs=label.unpriced_legs,
            partial=label.partial,
        )
        updated.append(closed)
        updated.append(child)
        existing.add(child_id)
        inserted = True
    if not inserted:
        raise ValueError(f"--roll {spec}: {thesis_id} is not in the watchlist")
    return updated


def apply_rolls(labels: list[Label], specs: list[str]) -> list[Label]:
    for spec in specs:
        labels = apply_roll(labels, spec)
    return labels


def _series(prices: pd.DataFrame, ticker: str) -> pd.Series | None:
    if ticker not in prices.columns:
        return None
    series = pd.to_numeric(prices[ticker], errors="coerce").dropna()
    if series.empty:
        return None
    return series.sort_index()


def _close_after(series: pd.Series, published: date, as_of: date) -> tuple[date, float] | None:
    for stamp, value in series.items():
        day = pd.Timestamp(stamp).date()
        if day <= published or day > as_of:
            continue
        price = float(value)
        if math.isfinite(price) and price > 0:
            return day, price
    return None


def _close_on_or_after(
    series: pd.Series, start: date, as_of: date
) -> tuple[date, float] | None:
    for stamp, value in series.items():
        day = pd.Timestamp(stamp).date()
        if day < start or day > as_of:
            continue
        price = float(value)
        if math.isfinite(price) and price > 0:
            return day, price
    return None


def _fx_on_day(prices: pd.DataFrame, currency: str, day: date, as_of: date) -> float | None:
    pair = fx_pair(currency)
    if pair is None:
        return 1.0
    series = _series(prices, pair)
    if series is None:
        return None
    # Prefer the same calendar day as the equity close; else the next print.
    for stamp, value in series.items():
        stamp_day = pd.Timestamp(stamp).date()
        if stamp_day < day or stamp_day > as_of:
            continue
        rate = float(value)
        if math.isfinite(rate) and rate > 0:
            return rate
    return None


def _leg_return(
    prices: pd.DataFrame,
    ticker: str,
    opened: date,
    horizon: date,
    as_of: date,
    *,
    local_currency: bool = False,
) -> float | None:
    series = _series(prices, ticker)
    if series is None:
        return None
    entry = _close_after(series, opened, as_of)
    exit_ = _close_on_or_after(series, horizon, as_of)
    if entry is None or exit_ is None or exit_[0] < entry[0]:
        return None
    entry_px = entry[1]
    exit_px = exit_[1]
    if not local_currency:
        currency = currency_for_ticker(ticker)
        if currency != "USD":
            entry_fx = _fx_on_day(prices, currency, entry[0], as_of)
            exit_fx = _fx_on_day(prices, currency, exit_[0], as_of)
            if entry_fx is None or exit_fx is None:
                return None
            entry_px *= entry_fx
            exit_px *= exit_fx
    return exit_px / entry_px - 1.0


def entry_session(label: Label, prices: pd.DataFrame, as_of: date) -> date | None:
    """First VOO close after the thesis was opened, else the earliest leg close."""
    if label.opened is None:
        return None
    voo = _series(prices, BENCHMARK)
    if voo is not None:
        hit = _close_after(voo, label.opened, as_of)
        if hit is not None:
            return hit[0]
    found: date | None = None
    for ticker in label.long_legs + label.short_legs:
        series = _series(prices, ticker)
        if series is None:
            continue
        hit = _close_after(series, label.opened, as_of)
        if hit is not None and (found is None or hit[0] < found):
            found = hit[0]
    return found


def excess_return(
    label: Label,
    prices: pd.DataFrame,
    as_of: date,
    weeks: int,
    *,
    local_currency: bool = False,
) -> tuple[float | None, bool]:
    """Basket return minus VOO.

    Returns ``(excess, partial)``. ``partial`` is true when any declared leg
    has no price at the horizon; excess is then left blank instead of averaging
    the remaining legs. Excess is also None when the week-count has not elapsed.
    """
    if label.opened is None:
        return None, False
    start = entry_session(label, prices, as_of)
    if start is None:
        return None, False
    horizon = start + timedelta(weeks=weeks)
    if as_of < horizon:
        return None, False
    if not label.long_legs:
        return None, False

    def _side_returns(tickers: tuple[str, ...]) -> tuple[list[float] | None, bool]:
        values: list[float] = []
        missing = False
        for ticker in tickers:
            result = _leg_return(
                prices,
                ticker,
                label.opened,
                horizon,
                as_of,
                local_currency=local_currency,
            )
            if result is None:
                missing = True
            else:
                values.append(result)
        if missing:
            return None, True
        if not values:
            return None, False
        return values, False

    long_returns, long_partial = _side_returns(label.long_legs)
    if long_partial:
        return None, True
    if long_returns is None:
        return None, False
    basket = sum(long_returns) / len(long_returns)
    if label.short_legs:
        short_returns, short_partial = _side_returns(label.short_legs)
        if short_partial:
            return None, True
        if short_returns is None:
            return None, False
        basket -= sum(short_returns) / len(short_returns)
    voo = _leg_return(
        prices,
        BENCHMARK,
        label.opened,
        horizon,
        as_of,
        local_currency=local_currency,
    )
    if voo is None:
        return None, False
    return basket - voo, False


def attach_returns(
    labels: list[Label],
    prices: pd.DataFrame,
    as_of: date,
    *,
    local_currency: bool = False,
) -> list[Label]:
    frame = _prepare_prices(prices)
    if frame.empty:
        return list(labels)
    attached: list[Label] = []
    for label in labels:
        values: dict[str, float | None] = {}
        partial = False
        for name, weeks in HORIZONS:
            excess, was_partial = excess_return(
                label, frame, as_of, weeks, local_currency=local_currency
            )
            values[name] = excess
            if was_partial:
                partial = True
        attached.append(
            replace(
                label,
                entry_session=entry_session(label, frame, as_of),
                partial=partial,
                **values,
            )
        )
    return attached


def price_tickers(labels: list[Label]) -> list[str]:
    ordered: list[str] = []
    for label in labels:
        for ticker in label.long_legs + label.short_legs:
            if ticker not in ordered:
                ordered.append(ticker)
    if BENCHMARK not in ordered:
        ordered.append(BENCHMARK)
    return ordered


def fx_currencies(labels: list[Label]) -> list[str]:
    """Non-USD currencies needed to convert label legs into USD."""
    found: list[str] = []
    for label in labels:
        for ticker in label.long_legs + label.short_legs:
            currency = currency_for_ticker(ticker)
            if currency != "USD" and currency not in found:
                found.append(currency)
    return found


def _iso(value: date | None) -> str:
    return "" if value is None else value.isoformat()


def _excess(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return ""
    return f"{value:.6f}"


def history_csv(rows: list[StatusRow]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=HISTORY_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                "thesis_id": row.thesis_id,
                "scored_on": row.scored_on.isoformat(),
                "status_raw": row.status_raw,
                "status_ordinal": row.status_ordinal,
                "note": row.note,
            }
        )
    return buffer.getvalue()


def labels_csv(labels: list[Label]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=LABEL_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for label in labels:
        writer.writerow(
            {
                "thesis_id": label.thesis_id,
                "linked_to": label.linked_to,
                "opened": _iso(label.opened),
                "closed_on": _iso(label.closed_on),
                "horizon_end": _iso(label.horizon_end),
                "instruments": label.instruments,
                "long_legs": ";".join(label.long_legs),
                "short_legs": ";".join(label.short_legs),
                "unpriced_legs": ";".join(label.unpriced_legs),
                "entry": label.entry,
                "entry_session": _iso(label.entry_session),
                "excess_4w": _excess(label.excess_4w),
                "excess_13w": _excess(label.excess_13w),
                "excess_26w": _excess(label.excess_26w),
                "partial": "true" if label.partial else "",
            }
        )
    return buffer.getvalue()


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--reports",
        type=Path,
        default=DEFAULT_REPORTS,
        help=f"Directory of YYYY-MM-DD.md weeklies (default: {DEFAULT_REPORTS})",
    )
    parser.add_argument(
        "--watchlist",
        type=Path,
        default=DEFAULT_WATCHLIST,
        help=f"Watchlist markdown (default: {DEFAULT_WATCHLIST})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_HISTORY,
        help=f"Status history CSV (default: {DEFAULT_HISTORY})",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=DEFAULT_LABELS,
        help=f"Label book CSV (default: {DEFAULT_LABELS})",
    )
    parser.add_argument(
        "--roll",
        action="append",
        default=[],
        metavar="THESIS:YYYY-MM-DD",
        help="Close THESIS on its original horizon and open THESISr1 ending on this date",
    )
    parser.add_argument(
        "--as-of",
        type=date.fromisoformat,
        default=date.today(),
        help="Excess returns stay blank when the horizon is after this date (default: today)",
    )
    parser.add_argument(
        "--no-prices",
        action="store_true",
        help="Do not download yfinance closes. Excess returns are left blank",
    )
    parser.add_argument(
        "--local-currency",
        action="store_true",
        help="Keep leg returns in local currency (skip FX conversion to USD)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    try:
        scores = parse_scorecards(args.reports)
        items = parse_watchlist(args.watchlist)
        labels = apply_rolls(build_labels(scores, items), list(args.roll))
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    if not args.no_prices:
        opened = [item.opened for item in items if item.opened is not None]
        start = min(opened).isoformat() if opened else args.as_of.isoformat()
        prices = fetch_closes(price_tickers(labels), start)
        if not args.local_currency:
            fx = fetch_fx_closes(fx_currencies(labels), start)
            if not fx.empty:
                if prices.empty:
                    prices = fx
                else:
                    prices = prices.join(fx, how="outer")
        labels = attach_returns(
            labels, prices, args.as_of, local_currency=args.local_currency
        )
    history_text = history_csv(scores)
    labels_text = labels_csv(labels)
    _write(args.output, history_text)
    _write(args.labels, labels_text)
    rolled = [label.thesis_id for label in labels if label.linked_to]
    summary = (
        f"{len(scores)} score rows -> {args.output}\n"
        f"{len(labels)} labels -> {args.labels}\n"
    )
    if rolled:
        summary += "rolled: " + ", ".join(rolled) + "\n"
    summary += "excess returns are blank where the 4, 13, or 26 week horizon has not elapsed\n"
    sys.stdout.write(summary)


if __name__ == "__main__":
    main()
