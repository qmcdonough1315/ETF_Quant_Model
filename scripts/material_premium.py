#!/usr/bin/env python3
"""Ex-China price premium for critical-material quotes.

For each material and grade, pair a China quote with the nearest ex-China
quote within MAX_PAIR_GAP_DAYS (default 7 calendar days). Europe is an
ex-China region. Quotes must share a unit. When currencies differ, convert
CNY to USD with data/supply_shock/fx_rates.csv (as-of rate on or before the
quote date) and skip pairs that lack an FX row. The premium is the natural
log of ex-China / China after any FX conversion. pair_gap_days is the
absolute calendar gap between the paired quotes.

The 4-week change is that premium minus the latest premium of the same
series on or before 28 calendar days earlier. A blank change means there
is no earlier premium.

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
DEFAULT_FX_CSV = ROOT / "data" / "supply_shock" / "fx_rates.csv"

# Calendar days between a China quote and an ex-China quote that may pair.
MAX_PAIR_GAP_DAYS = 7

COLUMNS = (
    "date",
    "material",
    "region",
    "price",
    "price_low",
    "price_high",
    "unit",
    "currency",
    "series",
    "grade",
    "source",
    "source_path",
)

FX_COLUMNS = (
    "date",
    "pair",
    "rate",
    "source",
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
    "grade",
    "currency",
    "unit",
    "ex_region",
    "china_price",
    "ex_china_price",
    "ex_china_premium",
    "pair_gap_days",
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
    price_low: float | None
    price_high: float | None
    unit: str
    currency: str
    series: str
    grade: str
    source: str
    source_path: str


@dataclass(frozen=True)
class FxRate:
    quoted_on: date
    pair: str
    rate: float
    source: str


@dataclass(frozen=True)
class Premium:
    quoted_on: date
    material: str
    grade: str
    currency: str
    unit: str
    ex_region: str
    china_price: float
    ex_china_price: float
    ex_china_premium: float
    pair_gap_days: int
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
    if not text:
        raise ValueError(f"{where}: {field} is required")
    if len(text) != 10 or text[4] != "-" or text[7] != "-":
        raise ValueError(f"{where}: {field} must be YYYY-MM-DD, got {value!r}")
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"{where}: {field} must be YYYY-MM-DD, got {value!r}") from exc


def _parse_price(value: str, where: str, field: str = "price") -> float:
    text = value.strip()
    whole, dot, frac = text.partition(".")
    if (
        not whole.isdigit()
        or (dot and not frac.isdigit())
        or text.count(".") > 1
    ):
        raise ValueError(f"{where}: {field} must be a positive number, got {value!r}")
    price = float(text)
    if not math.isfinite(price) or price <= 0:
        raise ValueError(f"{where}: {field} must be a positive number, got {value!r}")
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


def _optional_token(value: str, field: str, where: str) -> str:
    text = (value or "").strip()
    if not text:
        return ""
    if any(ch.isspace() for ch in text):
        raise ValueError(f"{where}: {field} must be a single token")
    return text


def _optional_price(value: str, where: str, field: str) -> float | None:
    text = (value or "").strip()
    if not text:
        return None
    return _parse_price(text, where, field=field)


def load_fx_rates(path: Path) -> list[FxRate]:
    """Load USD/CNY as-of rates. pair must be USD/CNY (CNY per 1 USD)."""
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: missing header")
        header = tuple(name.strip() for name in reader.fieldnames)
        if header != FX_COLUMNS:
            raise ValueError(f"{path}: columns must be {','.join(FX_COLUMNS)}")
        rows: list[FxRate] = []
        seen: set[tuple[date, str]] = set()
        for line_no, raw in enumerate(reader, start=2):
            where = f"{path}:{line_no}"
            quoted_on = _parse_date(raw.get("date") or "", "date", where)
            pair = _token(raw.get("pair") or "", "pair", where)
            if pair != "USD/CNY":
                raise ValueError(f"{where}: pair must be USD/CNY")
            key = (quoted_on, pair)
            if key in seen:
                raise ValueError(f"{where}: duplicate date/pair")
            seen.add(key)
            rows.append(
                FxRate(
                    quoted_on=quoted_on,
                    pair=pair,
                    rate=_parse_price(raw.get("rate") or "", where, field="rate"),
                    source=_required(raw.get("source") or "", "source", where),
                )
            )
    rows.sort(key=lambda item: item.quoted_on)
    return rows


def fx_rate_on_or_before(rates: list[FxRate], asof: date) -> FxRate | None:
    chosen: FxRate | None = None
    for row in rates:
        if row.quoted_on <= asof:
            chosen = row
        else:
            break
    return chosen


def cny_to_usd(amount_cny: float, rates: list[FxRate], asof: date) -> tuple[float, FxRate] | None:
    row = fx_rate_on_or_before(rates, asof)
    if row is None:
        return None
    return amount_cny / row.rate, row


def load_prices(path: Path) -> list[Price]:
    """Load material quotes. As-of dates are required on every row."""
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: missing header")
        header = tuple(name.strip() for name in reader.fieldnames)
        if header != COLUMNS:
            raise ValueError(f"{path}: columns must be {','.join(COLUMNS)}")
        rows: list[Price] = []
        seen: set[tuple[date, str, str, str, str, str, str]] = set()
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
            series = _token(raw.get("series") or "", "series", where)
            grade = _optional_token(raw.get("grade") or "", "grade", where)
            price_low = _optional_price(raw.get("price_low") or "", where, "price_low")
            price_high = _optional_price(raw.get("price_high") or "", where, "price_high")
            if (price_low is None) ^ (price_high is None):
                raise ValueError(f"{where}: price_low and price_high must both be set or both blank")
            if price_low is not None and price_high is not None and price_low > price_high:
                raise ValueError(f"{where}: price_low must be <= price_high")
            price = _parse_price(raw.get("price") or "", where)
            if price_low is not None and price_high is not None:
                midpoint = (price_low + price_high) / 2.0
                if not math.isclose(price, midpoint, rel_tol=0.0, abs_tol=1e-9):
                    raise ValueError(
                        f"{where}: price must be the midpoint of price_low/price_high"
                    )
            key = (quoted_on, material, region, unit, currency, series, grade)
            if key in seen:
                raise ValueError(
                    f"{where}: duplicate date/material/region/unit/currency/series/grade"
                )
            seen.add(key)
            rows.append(
                Price(
                    quoted_on=quoted_on,
                    material=material,
                    region=region,
                    price=price,
                    price_low=price_low,
                    price_high=price_high,
                    unit=unit,
                    currency=currency,
                    series=series,
                    grade=grade,
                    source=_required(raw.get("source") or "", "source", where),
                    source_path=_token(raw.get("source_path") or "", "source_path", where),
                )
            )
    return rows


def _series_key(row: Premium) -> tuple[str, str, str, str, str]:
    return (row.material, row.grade, row.currency, row.unit, row.ex_region)


def _to_pair_currency(
    row: Price,
    target_currency: str,
    rates: list[FxRate],
) -> tuple[float, str] | None:
    if row.currency == target_currency:
        return row.price, row.currency
    if row.currency == "CNY" and target_currency == "USD":
        converted = cny_to_usd(row.price, rates, row.quoted_on)
        if converted is None:
            return None
        return converted[0], "USD"
    return None


def ex_china_premiums(
    rows: list[Price],
    rates: list[FxRate] | None = None,
    max_gap_days: int = MAX_PAIR_GAP_DAYS,
) -> tuple[list[Premium], list[str]]:
    """Log premium for China vs nearest ex-China quote within max_gap_days.

    Quotes must share material, grade, and unit. Same-currency pairs keep that
    currency. A CNY quote pairs with a USD quote only when an FX row converts
    the CNY print. Returns (premiums, skip_messages).
    """
    fx_rows = [] if rates is None else rates
    china: list[Price] = []
    outside: list[Price] = []
    for row in rows:
        if row.region == "china":
            china.append(row)
        elif row.region in EX_CHINA_REGIONS:
            outside.append(row)
        else:
            raise ValueError(f"region must be one of {sorted(REGIONS)}")

    skips: list[str] = []
    paired: list[Premium] = []
    for row in outside:
        candidates: list[tuple[int, date, Price]] = []
        for base in china:
            if base.material != row.material or base.grade != row.grade:
                continue
            if base.unit != row.unit:
                continue
            gap = abs((row.quoted_on - base.quoted_on).days)
            if gap > max_gap_days:
                continue
            candidates.append((gap, base.quoted_on, base))
        if not candidates:
            continue
        candidates.sort(key=lambda item: (item[0], -item[1].toordinal()))
        gap, _, base = candidates[0]

        if base.currency == row.currency:
            china_px = base.price
            ex_px = row.price
            currency = row.currency
        elif {base.currency, row.currency} == {"CNY", "USD"}:
            china_conv = _to_pair_currency(base, "USD", fx_rows)
            ex_conv = _to_pair_currency(row, "USD", fx_rows)
            if china_conv is None or ex_conv is None:
                missing_on = base.quoted_on if china_conv is None else row.quoted_on
                skips.append(
                    f"skip {row.material}/{row.grade or 'ungraded'} "
                    f"{row.quoted_on.isoformat()} vs china {base.quoted_on.isoformat()}: "
                    f"no USD/CNY FX on or before {missing_on.isoformat()}"
                )
                continue
            china_px = china_conv[0]
            ex_px = ex_conv[0]
            currency = "USD"
        else:
            skips.append(
                f"skip {row.material}/{row.grade or 'ungraded'} "
                f"{row.quoted_on.isoformat()} vs china {base.quoted_on.isoformat()}: "
                f"unsupported currency pair {base.currency}/{row.currency}"
            )
            continue

        paired.append(
            Premium(
                quoted_on=row.quoted_on,
                material=row.material,
                grade=row.grade,
                currency=currency,
                unit=row.unit,
                ex_region=row.region,
                china_price=china_px,
                ex_china_price=ex_px,
                ex_china_premium=math.log(ex_px / china_px),
                pair_gap_days=gap,
                premium_change_4w=None,
            )
        )
    paired.sort(
        key=lambda item: (
            item.quoted_on,
            item.material,
            item.grade,
            item.ex_region,
            item.currency,
        )
    )

    by_series: dict[tuple[str, str, str, str, str], list[Premium]] = {}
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
                    grade=item.grade,
                    currency=item.currency,
                    unit=item.unit,
                    ex_region=item.ex_region,
                    china_price=item.china_price,
                    ex_china_price=item.ex_china_price,
                    ex_china_premium=item.ex_china_premium,
                    pair_gap_days=item.pair_gap_days,
                    premium_change_4w=change,
                )
            )
    dated.sort(
        key=lambda item: (
            item.quoted_on,
            item.material,
            item.grade,
            item.ex_region,
            item.currency,
        )
    )
    return dated, skips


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


def format_report(
    premiums: list[Premium], alerts: list[Alert], skips: list[str] | None = None
) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    _write_table(
        writer,
        PREMIUM_COLUMNS,
        [
            [
                item.quoted_on.isoformat(),
                item.material,
                item.grade,
                item.currency,
                item.unit,
                item.ex_region,
                _format_number(item.china_price),
                _format_number(item.ex_china_price),
                _format_number(item.ex_china_premium),
                item.pair_gap_days,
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
    if skips:
        writer.writerow([])
        writer.writerow(["skip"])
        for message in skips:
            writer.writerow([message])
    return buffer.getvalue()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV,
        help=f"Price file (default: {DEFAULT_CSV})",
    )
    parser.add_argument(
        "--fx-csv",
        type=Path,
        default=DEFAULT_FX_CSV,
        help=f"FX file (default: {DEFAULT_FX_CSV})",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    rows = load_prices(args.csv)
    rates = load_fx_rates(args.fx_csv) if args.fx_csv.exists() else []
    premiums, skips = ex_china_premiums(rows, rates=rates)
    sys.stdout.write(format_report(premiums, price_alerts(rows), skips=skips))


if __name__ == "__main__":
    main()
