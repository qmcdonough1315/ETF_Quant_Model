"""Indicator quote loader and tightening/easing report."""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

import pytest

from scripts.indicator_report import (
    DEFAULT_CSV,
    format_report,
    latest_snapshots,
    load_indicator_quotes,
    main,
)

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "indicator_quotes.csv"
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "supply_shock" / "sources" / "indicator-quotes.md"

HEADER = (
    "date,bottleneck,metric,value_low,value_high,unit,direction_good,"
    "source,source_path,confidence\n"
)


def test_fixture_and_shipped_paths_stay_in_repo():
    assert FIXTURE.is_file()
    assert "/workspace" not in FIXTURE.read_text()
    assert DEFAULT_CSV.is_file()
    assert SOURCE.is_file()
    assert "/workspace" not in DEFAULT_CSV.read_text()
    assert "/workspace" not in SOURCE.read_text()


def test_range_row_and_tightening_easing_flags():
    rows = load_indicator_quotes(FIXTURE)
    inventory = next(
        row for row in rows if row.metric == "memory_inventory_days"
    )
    assert inventory.value_low == 0
    assert inventory.value_high == 10
    assert inventory.midpoint == 5
    snapshots = { (item.quote.bottleneck, item.quote.metric): item for item in latest_snapshots(rows) }
    dram = snapshots[("HBM & DRAM", "dram_demand_fulfilment_pct")]
    assert dram.quote.quoted_on == date(2026, 12, 1)
    assert dram.quote.value_low == 50
    assert dram.quote.value_high == 60
    assert dram.change_vs_prior == pytest.approx(55 - 75)
    assert dram.flag == "tightening"  # higher is good; midpoint fell
    abf = snapshots[("ABF film & IC substrates", "high_end_abf_gap_2027_pct")]
    assert abf.quote.value_low == 40
    assert abf.change_vs_prior == pytest.approx(40 - 9.3)
    assert abf.flag == "tightening"  # lower is good; midpoint rose
    inventory_snap = snapshots[("HBM & DRAM", "memory_inventory_days")]
    assert inventory_snap.prior is None
    assert inventory_snap.change_vs_prior is None
    assert inventory_snap.flag == ""


def test_cli_prints_latest_per_metric(capsys):
    main(["--csv", str(FIXTURE)])
    out = capsys.readouterr().out
    rows = list(csv.DictReader(out.splitlines()))
    assert [row["metric"] for row in rows] == [
        "high_end_abf_gap_2027_pct",
        "dram_demand_fulfilment_pct",
        "memory_inventory_days",
    ]
    abf = rows[0]
    assert abf["date"] == "2026-12-02"
    assert abf["value_low"] == "40"
    assert abf["flag"] == "tightening"
    assert format_report(latest_snapshots(load_indicator_quotes(FIXTURE))) == out


def test_loader_rejects_undated_and_bad_direction(tmp_path):
    blank = tmp_path / "blank.csv"
    blank.write_text(
        HEADER
        + ",HBM & DRAM,memory_inventory_days,0,10,days,higher,x,tests/fixtures/x.csv,high\n"
    )
    with pytest.raises(ValueError, match="date is required"):
        load_indicator_quotes(blank)
    bad = tmp_path / "direction.csv"
    bad.write_text(
        HEADER
        + "2026-12-01,HBM & DRAM,memory_inventory_days,0,10,days,sideways,x,tests/fixtures/x.csv,high\n"
    )
    with pytest.raises(ValueError, match="direction_good"):
        load_indicator_quotes(bad)


def test_shipped_indicator_seeds_match_eq_m3():
    rows = list(csv.DictReader(DEFAULT_CSV.read_text().splitlines()))
    assert [
        (
            row["date"],
            row["bottleneck"],
            row["metric"],
            row["value_low"],
            row["value_high"],
            row["unit"],
            row["direction_good"],
            row["source"],
        )
        for row in rows
    ] == [
        (
            "2026-12-01",
            "HBM & DRAM",
            "memory_inventory_days",
            "0",
            "10",
            "days",
            "higher",
            "KB Securities via Seoul Economic Daily",
        ),
        (
            "2026-12-01",
            "HBM & DRAM",
            "dram_demand_fulfilment_pct",
            "50",
            "60",
            "pct",
            "higher",
            "KB Securities via Seoul Economic Daily",
        ),
        (
            "2026-12-01",
            "HBM & DRAM",
            "nand_demand_fulfilment_pct",
            "60",
            "70",
            "pct",
            "higher",
            "KB Securities via Seoul Economic Daily",
        ),
        (
            "2026-10-14",
            "ABF film & IC substrates",
            "high_end_abf_gap_2027_pct",
            "9.3",
            "9.3",
            "pct",
            "lower",
            "Morgan Stanley",
        ),
        (
            "2026-12-02",
            "ABF film & IC substrates",
            "high_end_abf_gap_2027_pct",
            "40",
            "40",
            "pct",
            "lower",
            "DIGITIMES Research",
        ),
        (
            "2026-12-03",
            "Optical fiber",
            "fiber_gap_2026_core_km",
            "180000000",
            "180000000",
            "core_km",
            "lower",
            "TrendForce via EE Times Taiwan",
        ),
        (
            "2026-10-30",
            "Power transformers & HV switchgear",
            "us_transformer_wait_weeks",
            "162",
            "162",
            "weeks",
            "lower",
            "Wood Mackenzie",
        ),
    ]
    loaded = load_indicator_quotes(DEFAULT_CSV)
    for row in loaded:
        assert (ROOT / row.source_path).is_file()
