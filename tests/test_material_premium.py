"""Ex-China log premium, 4-week change, and Dy/Ga threshold alerts.

The fixture under tests/fixtures/ is synthetic. Nothing in this file reads a
/workspace path. The shipped CSV is checked against quotes copied into the repo.
"""

from __future__ import annotations

import csv
import math
from datetime import date
from pathlib import Path

import pytest

from scripts.material_premium import (
    DEFAULT_CSV,
    PRICE_ALERTS,
    ex_china_premiums,
    load_prices,
    main,
    price_alerts,
)

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "material_prices.csv"
ROOT = Path(__file__).resolve().parents[1]
QUOTES = ROOT / "data" / "supply_shock" / "sources" / "material-price-quotes.md"

# Each shipped row, and a snippet of the briefing quote that states that price.
SEEDED = (
    (
        "2026-02-25",
        "dysprosium_oxide",
        "china",
        "327",
        "kg",
        "USD",
        "SMM",
        "25 Feb peak of $327/kg",
    ),
    (
        "2026-08-11",
        "tantalum_ingot",
        "china",
        "6650",
        "kg",
        "CNY",
        "TrendForce",
        "RMB 6,650/kg by 11 Aug 2026",
    ),
    (
        "2026-10-30",
        "dysprosium_oxide",
        "ex_china",
        "4100",
        "kg",
        "USD",
        "Platts",
        "about $4,100/kg (30 Oct)",
    ),
    (
        "2026-11-12",
        "gallium",
        "europe",
        "3450",
        "kg",
        "USD",
        "Benchmark",
        "from $3,450/kg two weeks earlier",
    ),
    (
        "2026-11-16",
        "germanium",
        "china",
        "30000",
        "kg",
        "CNY",
        "SMM",
        "¥30,000/kg on 16 Nov",
    ),
    (
        "2026-11-18",
        "antimony",
        "china",
        "86000",
        "t",
        "CNY",
        "CCMN",
        "¥86,000/t (18 Nov)",
    ),
    (
        "2026-11-19",
        "copper",
        "ex_china",
        "12526",
        "t",
        "USD",
        "Mining.com",
        "$12,526/t on 19 Nov",
    ),
    (
        "2026-11-25",
        "copper",
        "ex_china",
        "11682",
        "t",
        "USD",
        "The Edge",
        "$11,682/t intraday on 25 Nov",
    ),
    (
        "2026-11-25",
        "dysprosium_oxide",
        "china",
        "328",
        "kg",
        "USD",
        "SMM",
        "$328/kg on 25 Nov",
    ),
    (
        "2026-11-26",
        "dysprosium_oxide",
        "china",
        "1610",
        "kg",
        "CNY",
        "SMM",
        "¥1,610/kg on 26 Nov",
    ),
    (
        "2026-11-26",
        "gallium",
        "europe",
        "3150",
        "kg",
        "USD",
        "Benchmark",
        "$3,150/kg on 26 Nov",
    ),
    (
        "2026-11-26",
        "germanium",
        "europe",
        "15500",
        "kg",
        "USD",
        "Benchmark",
        "held at $15,500/kg",
    ),
    (
        "2026-11-27",
        "germanium",
        "china",
        "30666.67",
        "kg",
        "CNY",
        "100ppi",
        "¥30,666.67/kg on 27 Nov",
    ),
)


def _by_key(rows):
    return {(item.quoted_on, item.material, item.ex_region): item for item in rows}


def test_fixture_is_inside_the_repo():
    assert FIXTURE.is_file()
    assert FIXTURE.parts[-2] == "fixtures"
    text = FIXTURE.read_text()
    assert "/workspace" not in text
    assert "/workspace" not in str(FIXTURE)


def test_log_premium_when_china_and_an_outside_region_share_a_day():
    rows = ex_china_premiums(load_prices(FIXTURE))
    opening = _by_key(rows)
    ex_china = opening[(date(2026, 10, 1), "dysprosium_oxide", "ex_china")]
    europe = opening[(date(2026, 10, 1), "dysprosium_oxide", "europe")]
    assert ex_china.china_price == 100
    assert ex_china.ex_china_price == 200
    assert ex_china.ex_china_premium == pytest.approx(math.log(2))
    assert europe.ex_china_price == 800
    assert europe.ex_china_premium == pytest.approx(math.log(8))
    assert europe.ex_region == "europe"
    # Gallium has a China price only on 1 Nov, so the 1 Oct Europe print is unpaired.
    assert (date(2026, 10, 1), "gallium", "europe") not in opening
    gallium = opening[(date(2026, 11, 1), "gallium", "europe")]
    assert gallium.ex_china_premium == pytest.approx(math.log(4))
    # Same-day Europe print in yuan has no China yuan price, so it is not a premium.
    assert all(item.currency != "CNY" or item.material != "gallium" for item in rows)
    # Copper has no China print. Dysprosium on 6 Nov has no outside print.
    assert all(item.material != "copper" for item in rows)
    assert (date(2026, 11, 6), "dysprosium_oxide", "ex_china") not in opening
    assert (date(2026, 11, 6), "dysprosium_oxide", "europe") not in opening


def test_four_week_change_uses_the_latest_premium_on_or_before_day_minus_28():
    rows = _by_key(ex_china_premiums(load_prices(FIXTURE)))
    # 1 Sep has no earlier premium. 1 Oct is 30 days later, so it uses 1 Sep.
    assert rows[(date(2026, 9, 1), "dysprosium_oxide", "ex_china")].premium_change_4w is None
    october = rows[(date(2026, 10, 1), "dysprosium_oxide", "ex_china")]
    assert october.premium_change_4w == pytest.approx(math.log(2) - math.log(1.5))
    # Europe has no 1 Sep print, so its 1 Oct premium has no 4-week change.
    assert rows[(date(2026, 10, 1), "dysprosium_oxide", "europe")].premium_change_4w is None
    # 28 Oct is 27 days after 1 Oct, so 1 Oct is not yet four weeks back.
    # The change uses 1 Sep instead.
    assert rows[(date(2026, 10, 28), "dysprosium_oxide", "ex_china")].premium_change_4w == pytest.approx(
        math.log(2.5) - math.log(1.5)
    )
    # 29 Oct is 28 days after 1 Oct. 20 Oct is inside that window, and 1 Sep is
    # older, so the change goes back to 1 Oct.
    ex_china = rows[(date(2026, 10, 29), "dysprosium_oxide", "ex_china")]
    europe = rows[(date(2026, 10, 29), "dysprosium_oxide", "europe")]
    assert ex_china.premium_change_4w == pytest.approx(math.log(4) - math.log(2))
    assert europe.premium_change_4w == pytest.approx(math.log(16) - math.log(8))


def test_dy_fob_and_ga_europe_alerts_are_strict():
    alerts = price_alerts(load_prices(FIXTURE))
    fired = {(item.name, item.quoted_on, item.price) for item in alerts}
    assert fired == {
        ("dy_fob", date(2026, 11, 6), 331),
        ("ga_europe", date(2026, 11, 6), 3149),
    }
    assert PRICE_ALERTS["dy_fob"]["op"] == ">"
    assert PRICE_ALERTS["dy_fob"]["level"] == 330
    assert PRICE_ALERTS["ga_europe"]["op"] == "<"
    assert PRICE_ALERTS["ga_europe"]["level"] == 3150
    # 330 and 3150 sit on the line. Yuan dysprosium and Europe dysprosium do not.
    quiet = load_prices(FIXTURE)
    on_line = [row for row in quiet if row.quoted_on == date(2026, 11, 7)]
    assert price_alerts(on_line) == []
    yuan = [row for row in quiet if row.currency == "CNY" and row.material == "dysprosium_oxide"]
    assert yuan and price_alerts(yuan) == []


def test_cli_prints_premiums_then_alerts(capsys):
    main(["--csv", str(FIXTURE)])
    premium_text, alert_text = capsys.readouterr().out.split("\n\n", 1)
    premiums = list(csv.DictReader(premium_text.splitlines()))
    alerts = list(csv.DictReader(alert_text.splitlines()))
    first = premiums[0]
    assert first["date"] == "2026-09-01"
    assert first["ex_region"] == "ex_china"
    assert first["ex_china_premium"] == f"{math.log(1.5):.12g}"
    assert first["premium_change_4w"] == ""
    later = next(
        row
        for row in premiums
        if row["date"] == "2026-10-29" and row["ex_region"] == "ex_china"
    )
    assert later["china_price"] == "100"
    assert later["ex_china_price"] == "400"
    assert float(later["premium_change_4w"]) == pytest.approx(math.log(2))
    assert [(row["alert"], row["date"], row["price"]) for row in alerts] == [
        ("dy_fob", "2026-11-06", "331"),
        ("ga_europe", "2026-11-06", "3149"),
    ]


def test_loader_rejects_a_bad_region_a_bad_price_and_a_duplicate(tmp_path):
    header = "date,material,region,price,unit,currency,source,source_path\n"
    bad_region = tmp_path / "region.csv"
    bad_region.write_text(header + "2026-11-25,gallium,rotterdam,1,kg,USD,x,tests/fixtures/x.csv\n")
    with pytest.raises(ValueError, match="region"):
        load_prices(bad_region)
    bad_price = tmp_path / "price.csv"
    bad_price.write_text(header + "2026-11-25,gallium,europe,0,kg,USD,x,tests/fixtures/x.csv\n")
    with pytest.raises(ValueError, match="price"):
        load_prices(bad_price)
    duplicate = tmp_path / "duplicate.csv"
    duplicate.write_text(
        header
        + "2026-11-25,gallium,europe,1,kg,USD,x,tests/fixtures/x.csv\n"
        + "2026-11-25,gallium,europe,2,kg,USD,x,tests/fixtures/x.csv\n"
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_prices(duplicate)


def test_shipped_prices_are_the_quoted_prints_and_do_not_alert():
    text = DEFAULT_CSV.read_text()
    quotes = QUOTES.read_text()
    assert "/workspace" not in text
    assert "/workspace" not in quotes
    rows = list(csv.DictReader(text.splitlines()))
    assert [
        (
            row["date"],
            row["material"],
            row["region"],
            row["price"],
            row["unit"],
            row["currency"],
            row["source"],
            row["source_path"],
        )
        for row in rows
    ] == [
        (*seed[:7], "data/supply_shock/sources/material-price-quotes.md") for seed in SEEDED
    ]
    for *_, snippet in SEEDED:
        assert snippet in quotes
    loaded = load_prices(DEFAULT_CSV)
    for row in loaded:
        assert (ROOT / row.source_path).is_file()
        assert "/workspace" not in row.source_path
    # No seeded day has both a China price and an outside price in one currency.
    assert ex_china_premiums(loaded) == []
    # 328 is not above 330, and 3150 is not below 3150.
    assert price_alerts(loaded) == []
