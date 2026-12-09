"""Ex-China log premium, gap pairing, FX conversion, and Dy/Ga alerts.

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
    DEFAULT_FX_CSV,
    MAX_PAIR_GAP_DAYS,
    PRICE_ALERTS,
    ex_china_premiums,
    load_fx_rates,
    load_prices,
    main,
    price_alerts,
)

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "material_prices.csv"
FX_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "fx_rates.csv"
ROOT = Path(__file__).resolve().parents[1]
QUOTES = ROOT / "data" / "supply_shock" / "sources" / "material-price-quotes.md"

HEADER = (
    "date,material,region,price,price_low,price_high,unit,currency,series,grade,"
    "source,source_path\n"
)

# Each shipped row, and a snippet of the briefing quote that states that price.
SEEDED = (
    (
        "2026-02-25",
        "dysprosium_oxide",
        "china",
        "327",
        "",
        "",
        "kg",
        "USD",
        "smm_fob",
        "",
        "SMM",
        "25 Feb peak of $327/kg",
    ),
    (
        "2026-08-11",
        "tantalum_ingot",
        "china",
        "6650",
        "",
        "",
        "kg",
        "CNY",
        "trendforce_ingot",
        "",
        "TrendForce",
        "RMB 6,650/kg by 11 Aug 2026",
    ),
    (
        "2026-10-30",
        "dysprosium_oxide",
        "ex_china",
        "4100",
        "",
        "",
        "kg",
        "USD",
        "platts_cif_north_america",
        "",
        "Platts",
        "about $4,100/kg (30 Oct)",
    ),
    (
        "2026-11-12",
        "gallium",
        "europe",
        "3450",
        "",
        "",
        "kg",
        "USD",
        "benchmark_cif_europe",
        "99.99",
        "Benchmark",
        "from $3,450/kg two weeks earlier",
    ),
    (
        "2026-11-16",
        "germanium",
        "china",
        "30000",
        "",
        "",
        "kg",
        "CNY",
        "smm_ingot",
        "",
        "SMM",
        "¥30,000/kg on 16 Nov",
    ),
    (
        "2026-11-18",
        "antimony",
        "china",
        "86000",
        "",
        "",
        "t",
        "CNY",
        "ccmn_domestic",
        "",
        "CCMN",
        "¥86,000/t (18 Nov)",
    ),
    (
        "2026-11-19",
        "copper",
        "ex_china",
        "12526",
        "",
        "",
        "t",
        "USD",
        "lme_settlement",
        "",
        "Mining.com",
        "$12,526/t on 19 Nov",
    ),
    (
        "2026-11-25",
        "copper",
        "ex_china",
        "11682",
        "",
        "",
        "t",
        "USD",
        "lme_threemonth",
        "",
        "The Edge",
        "$11,682/t intraday on 25 Nov",
    ),
    (
        "2026-11-25",
        "dysprosium_oxide",
        "china",
        "328",
        "",
        "",
        "kg",
        "USD",
        "smm_fob",
        "",
        "SMM",
        "$328/kg on 25 Nov",
    ),
    (
        "2026-11-26",
        "dysprosium_oxide",
        "china",
        "1610",
        "",
        "",
        "kg",
        "CNY",
        "smm_domestic",
        "",
        "SMM",
        "¥1,610/kg on 26 Nov",
    ),
    (
        "2026-11-26",
        "gallium",
        "europe",
        "3150",
        "",
        "",
        "kg",
        "USD",
        "benchmark_cif_europe",
        "99.99",
        "Benchmark",
        "$3,150/kg on 26 Nov",
    ),
    (
        "2026-11-26",
        "germanium",
        "europe",
        "15500",
        "",
        "",
        "kg",
        "USD",
        "benchmark_cif_europe",
        "",
        "Benchmark",
        "held at $15,500/kg",
    ),
    (
        "2026-11-27",
        "germanium",
        "china",
        "30666.67",
        "",
        "",
        "kg",
        "CNY",
        "ppi_100",
        "",
        "100ppi",
        "¥30,666.67/kg on 27 Nov",
    ),
    (
        "2026-12-02",
        "dysprosium_oxide",
        "china",
        "326",
        "",
        "",
        "kg",
        "USD",
        "smm_fob",
        "",
        "SMM",
        "$326/kg on 2 Dec",
    ),
    (
        "2026-12-02",
        "dysprosium_oxide",
        "china",
        "1525000",
        "1500000",
        "1550000",
        "t",
        "CNY",
        "smm_domestic",
        "",
        "SMM",
        "1.50-1.55M yuan/t",
    ),
    (
        "2026-12-02",
        "terbium_oxide",
        "china",
        "6540000",
        "6500000",
        "6580000",
        "t",
        "CNY",
        "smm_domestic",
        "",
        "SMM",
        "6.50-6.58M yuan/t",
    ),
    (
        "2026-12-02",
        "germanium",
        "ex_china",
        "6125",
        "",
        "",
        "kg",
        "USD",
        "komis_international",
        "99.99",
        "KOMIS",
        "$6,125/kg on 2 Dec",
    ),
    (
        "2026-12-03",
        "tantalum_ore",
        "china",
        "200.5",
        "198",
        "203",
        "lb",
        "USD",
        "smm_cif_china",
        "30pct_ore",
        "SMM",
        "$198-203/lb on 3 Dec",
    ),
)


def _premiums(path: Path = FIXTURE, fx_path: Path | None = FX_FIXTURE):
    rates = load_fx_rates(fx_path) if fx_path is not None else []
    premiums, skips = ex_china_premiums(load_prices(path), rates=rates)
    return premiums, skips


def _by_key(rows):
    return {(item.quoted_on, item.material, item.ex_region): item for item in rows}


def test_fixture_is_inside_the_repo():
    assert FIXTURE.is_file()
    assert FIXTURE.parts[-2] == "fixtures"
    text = FIXTURE.read_text()
    assert "/workspace" not in text
    assert "/workspace" not in str(FIXTURE)
    assert MAX_PAIR_GAP_DAYS == 7


def test_log_premium_when_china_and_an_outside_region_share_a_day():
    rows, _ = _premiums()
    opening = _by_key(rows)
    ex_china = opening[(date(2026, 10, 1), "dysprosium_oxide", "ex_china")]
    europe = opening[(date(2026, 10, 1), "dysprosium_oxide", "europe")]
    assert ex_china.china_price == 100
    assert ex_china.ex_china_price == 200
    assert ex_china.ex_china_premium == pytest.approx(math.log(2))
    assert ex_china.pair_gap_days == 0
    assert europe.ex_china_price == 800
    assert europe.ex_china_premium == pytest.approx(math.log(8))
    assert europe.ex_region == "europe"
    # Gallium has a China price only on 1 Nov, so the 1 Oct Europe print is unpaired.
    assert (date(2026, 10, 1), "gallium", "europe") not in opening
    gallium = opening[(date(2026, 11, 1), "gallium", "europe")]
    assert gallium.ex_china_premium == pytest.approx(math.log(4))
    # Copper has no China print.
    assert all(item.material != "copper" for item in rows)


def test_five_day_gap_pairs_ten_day_gap_does_not_and_grade_must_match():
    rows, skips = _premiums()
    by_key = _by_key(rows)
    # China 10 Nov CNY 7000 / FX 7 = USD 1000; ex-China 15 Nov USD 2000; gap 5.
    five = by_key[(date(2026, 11, 15), "germanium", "ex_china")]
    assert five.pair_gap_days == 5
    assert five.china_price == pytest.approx(1000)
    assert five.ex_china_price == 2000
    assert five.currency == "USD"
    assert five.ex_china_premium == pytest.approx(math.log(2))
    assert five.grade == "99.99"
    # Grade 99.999 on 12 Nov does not match China grade 99.99.
    assert (date(2026, 11, 12), "germanium", "ex_china") not in by_key
    # 20 Nov is 10 days after 10 Nov (> MAX_PAIR_GAP_DAYS default 7).
    assert (date(2026, 11, 20), "germanium", "ex_china") not in by_key
    assert skips == []


def test_cny_conversion_skips_when_fx_missing(tmp_path):
    prices = tmp_path / "prices.csv"
    prices.write_text(
        HEADER
        + "2026-11-10,germanium,china,7000,,,kg,CNY,ppi_100,99.99,x,tests/fixtures/x.csv\n"
        + "2026-11-15,germanium,ex_china,2000,,,kg,USD,komis_international,99.99,x,tests/fixtures/x.csv\n"
    )
    rows, skips = ex_china_premiums(load_prices(prices), rates=[])
    assert rows == []
    assert len(skips) == 1
    assert "no USD/CNY FX" in skips[0]


def test_undated_quotes_are_rejected(tmp_path):
    blank = tmp_path / "blank_date.csv"
    blank.write_text(
        HEADER + ",germanium,china,1,,,kg,USD,smm_ingot,,x,tests/fixtures/x.csv\n"
    )
    with pytest.raises(ValueError, match="date is required"):
        load_prices(blank)


def test_four_week_change_uses_the_latest_premium_on_or_before_day_minus_28():
    rows, _ = _premiums()
    keyed = _by_key(rows)
    # 1 Sep has no earlier premium. 1 Oct is 30 days later, so it uses 1 Sep.
    assert keyed[(date(2026, 9, 1), "dysprosium_oxide", "ex_china")].premium_change_4w is None
    october = keyed[(date(2026, 10, 1), "dysprosium_oxide", "ex_china")]
    assert october.premium_change_4w == pytest.approx(math.log(2) - math.log(1.5))
    # Europe has no 1 Sep print, so its 1 Oct premium has no 4-week change.
    assert keyed[(date(2026, 10, 1), "dysprosium_oxide", "europe")].premium_change_4w is None
    # 28 Oct is 27 days after 1 Oct, so 1 Oct is not yet four weeks back.
    # The change uses 1 Sep instead.
    assert keyed[(date(2026, 10, 28), "dysprosium_oxide", "ex_china")].premium_change_4w == pytest.approx(
        math.log(2.5) - math.log(1.5)
    )
    # 29 Oct is 28 days after 1 Oct. 20 Oct is inside that window, and 1 Sep is
    # older, so the change goes back to 1 Oct.
    ex_china = keyed[(date(2026, 10, 29), "dysprosium_oxide", "ex_china")]
    europe = keyed[(date(2026, 10, 29), "dysprosium_oxide", "europe")]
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
    main(["--csv", str(FIXTURE), "--fx-csv", str(FX_FIXTURE)])
    premium_text, rest = capsys.readouterr().out.split("\n\n", 1)
    alert_text = rest.split("\n\n", 1)[0]
    premiums = list(csv.DictReader(premium_text.splitlines()))
    alerts = list(csv.DictReader(alert_text.splitlines()))
    first = premiums[0]
    assert first["date"] == "2026-09-01"
    assert first["ex_region"] == "ex_china"
    assert first["pair_gap_days"] == "0"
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
    ge = next(row for row in premiums if row["date"] == "2026-11-15")
    assert ge["pair_gap_days"] == "5"
    assert ge["china_price"] == "1000"
    assert [(row["alert"], row["date"], row["price"]) for row in alerts] == [
        ("dy_fob", "2026-11-06", "331"),
        ("ga_europe", "2026-11-06", "3149"),
    ]


def test_loader_rejects_a_bad_region_a_bad_price_and_a_duplicate(tmp_path):
    bad_region = tmp_path / "region.csv"
    bad_region.write_text(
        HEADER + "2026-11-25,gallium,rotterdam,1,,,kg,USD,x,99.99,x,tests/fixtures/x.csv\n"
    )
    with pytest.raises(ValueError, match="region"):
        load_prices(bad_region)
    bad_price = tmp_path / "price.csv"
    bad_price.write_text(
        HEADER + "2026-11-25,gallium,europe,0,,,kg,USD,x,99.99,x,tests/fixtures/x.csv\n"
    )
    with pytest.raises(ValueError, match="price"):
        load_prices(bad_price)
    duplicate = tmp_path / "duplicate.csv"
    duplicate.write_text(
        HEADER
        + "2026-11-25,gallium,europe,1,,,kg,USD,x,99.99,x,tests/fixtures/x.csv\n"
        + "2026-11-25,gallium,europe,2,,,kg,USD,x,99.99,x,tests/fixtures/x.csv\n"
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
            row["price_low"],
            row["price_high"],
            row["unit"],
            row["currency"],
            row["series"],
            row["grade"],
            row["source"],
            row["source_path"],
        )
        for row in rows
    ] == [
        (*seed[:11], "data/supply_shock/sources/material-price-quotes.md") for seed in SEEDED
    ]
    for *_, snippet in SEEDED:
        assert snippet in quotes
    loaded = load_prices(DEFAULT_CSV)
    for row in loaded:
        assert (ROOT / row.source_path).is_file()
        assert "/workspace" not in row.source_path
    rates = load_fx_rates(DEFAULT_FX_CSV)
    premiums, _ = ex_china_premiums(loaded, rates=rates)
    # Ge China (blank grade) pairs with Benchmark Europe (blank grade) after FX.
    assert any(
        item.material == "germanium" and item.ex_region == "europe" for item in premiums
    )
    # KOMIS 99.99 does not share a China grade-99.99 print in the shipped file.
    assert all(item.grade != "99.99" or item.material != "germanium" for item in premiums)
    # 328/326 are not above 330, and 3150 is not below 3150.
    assert price_alerts(loaded) == []
