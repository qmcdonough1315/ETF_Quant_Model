#!/usr/bin/env python3
"""Ex-China price premium for critical-material quotes.

For each material and date where a China price and an ex-China price share
a unit and a currency, the premium is the natural log of ex-China / China.
Europe is an ex-China region: a CIF Europe print is the numerator when the
China print matches on unit and currency. The 4-week change is that premium
minus the latest premium of the same series on or before 28 calendar days
earlier. A blank change means there is no earlier premium.

PRICE_ALERTS is the threshold table. Dysprosium oxide in China, quoted in
USD per kg (the FOB print), alerts above 330. Gallium in Europe, quoted in
USD per kg, alerts below 3150. The level itself does not alert.

Reads data/supply_shock/material_prices.csv. Does not call Supabase or a
market-data vendor. Pass --csv to point at another file. Tests use synthetic
rows and do not read a path outside this repo.
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_CSV = ROOT / "data" / "supply_shock" / "material_prices.csv"

COLUMNS = (
    "date",
    "material",
    "region",
    "price",
    "unit",
    "currency",
    "source",
    "source_path",
)

REGIONS = frozenset({"china", "ex_china", "europe"})
EX_CHINA_REGIONS = frozenset({"ex_china", "europe"})

# Calendar days, not exchange sessions. Quotes in the briefings are sparse.
FOUR_WEEKS = timedelta(days=28)

# Strict comparisons. 330 and 3150 themselves do not alert.
# Dy is the China FOB oxide print (USD/kg). The domestic yuan print is a
# different currency, so it does not use this rule. Ga is CIF Europe, USD/kg.
PRICE_ALERTS = {
    "dy_fob": {
        "material": "dysprosium_oxide",
        "region": "china",
        "currency": "USD",
        "unit": "kg",
        "op": ">",
        "level": 330.0,
    },
    "ga_europe": {
        "material": "gallium",
        "region": "europe",
        "currency": "USD",
        "unit": "kg",
        "op": "<",
        "level": 3150.0,
    },
}

PREMIUM_COLUMNS = (
    "date",
    "material",
    "currency",
    "unit",
    "ex_region",
    "china_price",
    "ex_china_price",
    "ex_china_premium",
    "premium_change_4w",
)

ALERT_COLUMNS = (
    "alert",
    "date",
    "material",
    "region",
    "price",
    "unit",
    "currency",
    "op",
    "level",
)


@dataclass(frozen=True)
class Price:
    quoted_on: date
    material: str
    region: str
    price: float
    unit: str
    currency: str
    source: str
    source_path: str


@dataclass(frozen=True)
class Premium:
    quoted_on: date
    material: str
    currency: str
    unit: str
    ex_region: str
    china_price: float
    ex_china_price: float
    ex_china_premium: float
    premium_change_4w: float | None


@dataclass(frozen=True)
class Alert:
    name: str
    quoted_on: date
    material: str
    region: str
    price: float
    unit: str
    currency: str
    op: str
    level: float


def _parse_date(value: str, field: str, where: str) -> date:
    text = value.strip()
    if len(text) != 10 or text[4] != "-" or text[7] != "-":
        raise ValueError(f"{where}: {field} must be YYYY-MM-DD, got {value!r}")
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"{where}: {field} must be YYYY-MM-DD, got {value!r}") from exc


def _parse_price(value: str, where: str) -> float:
    text = value.strip()
    whole, dot, frac = text.partition(".")
    if (
        not whole.isdigit()
        or (dot and not frac.isdigit())
        or text.count(".") > 1
    ):
        raise ValueError(f"{where}: price must be a positive number, got {value!r}")
    price = float(text)
    if not math.isfinite(price) or price <= 0:
        raise ValueError(f"{where}: price must be a positive number, got {value!r}")
    return price


def _token(value: str, field: str, where: str) -> str:
    text = value.strip()
    if not text or any(ch.isspace() for ch in text):
        raise ValueError(f"{where}: {field} must be a single token")
    return text


def _required(value: str, field: str, where: str) -> str:
    text = value.strip()
    if not text:
        raise ValueError(f"{where}: {field} is required")
    return text


def load_prices(path: Path) -> list[Price]:
    """Load material quotes. One row per date, material, region, unit, currency."""
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: missing header")
        header = tuple(name.strip() for name in reader.fieldnames)
        if header != COLUMNS:
            raise ValueError(f"{path}: columns must be {','.join(COLUMNS)}")
        rows: list[Price] = []
        seen: set[tuple[date, str, str, str, str]] = set()
        for line_no, raw in enumerate(reader, start=2):
            material = (raw.get("material") or "").strip()
            where = f"{path}:{line_no} ({material or 'row'})"
            material = _token(raw.get("material") or "", "material", where)
            region = _token(raw.get("region") or "", "region", where)
            if region not in REGIONS:
                raise ValueError(f"{where}: region must be one of {sorted(REGIONS)}")
            quoted_on = _parse_date(raw.get("date") or "", "date", where)
            unit = _token(raw.get("unit") or "", "unit", where)
            currency = _token(raw.get("currency") or "", "currency", where)
            key = (quoted_on, material, region, unit, currency)
            if key in seen:
                raise ValueError(
                    f"{where}: duplicate date/material/region/unit/currency"
                )
            seen.add(key)
            rows.append(
                Price(
                    quoted_on=quoted_on,
                    material=material,
                    region=region,
                    price=_parse_price(raw.get("price") or "", where),
                    unit=unit,
                    currency=currency,
                    source=_required(raw.get("source") or "", "source", where),
                    source_path=_token(raw.get("source_path") or "", "source_path", where),
                )
            )
    return rows


def _series_key(row: Premium) -> tuple[str, str, str, str]:
    return (row.material, row.currency, row.unit, row.ex_region)


def ex_china_premiums(rows: list[Price]) -> list[Premium]:
    """Log premium on dates where both a China price and an ex-China price exist.

    The two prices must share a material, date, unit, and currency. `ex_china`
    and `europe` are both numerators. Two outside regions on the same day
    produce two premiums. The 4-week change uses earlier premiums of that
    same series only.
    """
    china: dict[tuple[date, str, str, str], Price] = {}
    outside: list[Price] = []
    for row in rows:
        if row.region == "china":
            key = (row.quoted_on, row.material, row.unit, row.currency)
            if key in china:
                raise ValueError(
                    "two China prices for "
                    f"{row.material} on {row.quoted_on.isoformat()} "
                    f"({row.currency}/{row.unit})"
                )
            china[key] = row
        elif row.region in EX_CHINA_REGIONS:
            outside.append(row)
        else:
            raise ValueError(f"region must be one of {sorted(REGIONS)}")

    paired: list[Premium] = []
    for row in outside:
        base = china.get((row.quoted_on, row.material, row.unit, row.currency))
        if base is None:
            continue
        paired.append(
            Premium(
                quoted_on=row.quoted_on,
                material=row.material,
                currency=row.currency,
                unit=row.unit,
                ex_region=row.region,
                china_price=base.price,
                ex_china_price=row.price,
                ex_china_premium=math.log(row.price / base.price),
                premium_change_4w=None,
            )
        )
    paired.sort(key=lambda item: (item.quoted_on, item.material, item.ex_region, item.currency))

    by_series: dict[tuple[str, str, str, str], list[Premium]] = {}
    for item in paired:
        by_series.setdefault(_series_key(item), []).append(item)

    dated: list[Premium] = []
    for series in by_series.values():
        series.sort(key=lambda item: item.quoted_on)
        for index, item in enumerate(series):
            cutoff = item.quoted_on - FOUR_WEEKS
            prior = None
            for earlier in series[:index]:
                if earlier.quoted_on <= cutoff:
                    prior = earlier
            change = None if prior is None else item.ex_china_premium - prior.ex_china_premium
            dated.append(
                Premium(
                    quoted_on=item.quoted_on,
                    material=item.material,
                    currency=item.currency,
                    unit=item.unit,
                    ex_region=item.ex_region,
                    china_price=item.china_price,
                    ex_china_price=item.ex_china_price,
                    ex_china_premium=item.ex_china_premium,
                    premium_change_4w=change,
                )
            )
    dated.sort(key=lambda item: (item.quoted_on, item.material, item.ex_region, item.currency))
    return dated


def _crossed(price: float, op: str, level: float) -> bool:
    if op == ">":
        return price > level
    if op == "<":
        return price < level
    raise ValueError(f"alert op must be > or <, got {op!r}")


def price_alerts(
    rows: list[Price], alerts: dict[str, dict[str, object]] | None = None
) -> list[Alert]:
    """Rows that cross a threshold. The threshold level itself does not alert."""
    rules = PRICE_ALERTS if alerts is None else alerts
    found: list[Alert] = []
    for row in rows:
        for name, rule in rules.items():
            if row.material != rule["material"] or row.region != rule["region"]:
                continue
            if row.currency != rule["currency"] or row.unit != rule["unit"]:
                continue
            level = float(str(rule["level"]))
            op = str(rule["op"])
            if _crossed(row.price, op, level):
                found.append(
                    Alert(
                        name=name,
                        quoted_on=row.quoted_on,
                        material=row.material,
                        region=row.region,
                        price=row.price,
                        unit=row.unit,
                        currency=row.currency,
                        op=op,
                        level=level,
                    )
                )
    found.sort(key=lambda item: (item.quoted_on, item.material, item.region, item.name))
    return found


def _format_number(value: float) -> str:
    if math.isfinite(value) and value == math.trunc(value) and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.12g}"


def _write_table(writer: csv.writer, header: tuple[str, ...], body: list[list[object]]) -> None:
    writer.writerow(header)
    for row in body:
        writer.writerow(row)


def format_report(premiums: list[Premium], alerts: list[Alert]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    _write_table(
        writer,
        PREMIUM_COLUMNS,
        [
            [
                item.quoted_on.isoformat(),
                item.material,
                item.currency,
                item.unit,
                item.ex_region,
                _format_number(item.china_price),
                _format_number(item.ex_china_price),
                _format_number(item.ex_china_premium),
                "" if item.premium_change_4w is None else _format_number(item.premium_change_4w),
            ]
            for item in premiums
        ],
    )
    writer.writerow([])
    _write_table(
        writer,
        ALERT_COLUMNS,
        [
            [
                item.name,
                item.quoted_on.isoformat(),
                item.material,
                item.region,
                _format_number(item.price),
                item.unit,
                item.currency,
                item.op,
                _format_number(item.level),
            ]
            for item in alerts
        ],
    )
    return buffer.getvalue()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV,
        help=f"Price file (default: {DEFAULT_CSV})",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    rows = load_prices(args.csv)
    sys.stdout.write(format_report(ex_china_premiums(rows), price_alerts(rows)))


if __name__ == "__main__":
    main()
