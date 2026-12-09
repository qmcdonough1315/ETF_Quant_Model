"""As-of filter and supersede rules for the supply-shock catalyst calendar.

Fixtures live under tests/fixtures/. Nothing in this file reads a /workspace path.
"""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

import pytest

from scripts.catalyst_calendar import (
    DEFAULT_CSV,
    active_catalysts,
    bucket_for_days,
    etf_universe,
    load_catalysts,
    main,
)

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "catalysts_calendar.csv"
UNKNOWN_ETF = Path(__file__).resolve().parent / "fixtures" / "catalysts_unknown_etf.csv"
ROOT = Path(__file__).resolve().parents[1]


def _keys(asof: str, path: Path = FIXTURE) -> list[tuple[str, int]]:
    listings = active_catalysts(load_catalysts(path), date.fromisoformat(asof))
    return [(item.catalyst_id, item.version) for item in listings]


def _by_id(asof: str) -> dict[tuple[str, int], object]:
    listings = active_catalysts(load_catalysts(FIXTURE), date.fromisoformat(asof))
    return {(item.catalyst_id, item.version): item for item in listings}


def test_fixture_is_inside_the_repo():
    assert FIXTURE.is_file()
    assert FIXTURE.parts[-2] == "fixtures"
    text = FIXTURE.read_text()
    assert "/workspace" not in text
    assert "/workspace" not in str(FIXTURE)


def test_asof_hides_catalysts_announced_later():
    # later is announced 2026-12-15. The boundary is inclusive.
    assert ("later", 1) not in _keys("2026-12-14")
    assert ("later", 1) in _keys("2026-12-15")
    listed = active_catalysts(load_catalysts(FIXTURE), date(2026, 12, 14))
    assert all(item.announced_date <= date(2026, 12, 14) for item in listed)


def test_blank_announced_date_is_never_known():
    assert ("no_announce", 1) not in _keys("2027-06-01")


def test_superseded_version_stays_until_the_extension_is_announced():
    before = _by_id("2026-11-23")
    after = _by_id("2026-11-24")
    assert ("ga", 1) in before
    assert ("ga", 2) not in before
    assert before[("ga", 1)].recorded_status == "superseded"
    assert before[("ga", 1)].bucket == "<=30"
    assert before[("ga", 1)].linked_etfs == ("REMX",)
    assert ("ga", 1) not in after
    assert ("ga", 2) in after
    assert after[("ga", 2)].recorded_status == "active"
    assert after[("ga", 2)].n_extensions == 1
    assert after[("ga", 2)].notice_days == 3
    assert after[("ga", 2)].effective_date == date(2027, 1, 27)
    assert after[("ga", 2)].days_to_catalyst == 64
    assert after[("ga", 2)].bucket == "31-90"


def test_only_the_latest_known_version_of_a_chain_is_listed():
    assert ("chain", 1) in _keys("2026-11-09")
    assert ("chain", 2) not in _keys("2026-11-09")
    assert ("chain", 3) not in _keys("2026-11-09")
    mid = _keys("2026-11-10")
    assert ("chain", 1) not in mid
    assert ("chain", 2) in mid
    assert ("chain", 3) not in mid
    done = _keys("2026-11-20")
    assert ("chain", 1) not in done
    assert ("chain", 2) not in done
    assert ("chain", 3) in done


def test_higher_known_version_replaces_an_older_row_still_marked_active():
    assert _keys("2026-11-23").count(("lag", 1)) == 1
    assert ("lag", 2) not in _keys("2026-11-23")
    on_day = _keys("2026-11-24")
    assert ("lag", 1) not in on_day
    assert ("lag", 2) in on_day


def test_supersede_can_point_at_a_different_catalyst_id():
    assert ("rename", 1) in _keys("2026-11-23")
    assert ("renamed", 1) not in _keys("2026-11-23")
    assert ("rename", 1) not in _keys("2026-11-24")
    assert ("renamed", 1) in _keys("2026-11-24")


def test_cancelled_and_held_are_not_active():
    keys = set(_keys("2026-12-01"))
    assert ("cancelled_one", 1) not in keys
    assert ("held_one", 1) not in keys
    assert ("extended_open", 1) in keys


def test_include_held_lists_held_rows_with_outcome():
    hidden = active_catalysts(load_catalysts(FIXTURE), date(2026, 12, 1))
    assert all(item.recorded_status != "held" for item in hidden)
    shown = active_catalysts(
        load_catalysts(FIXTURE), date(2026, 12, 1), include_held=True
    )
    held = next(item for item in shown if item.catalyst_id == "held_one")
    assert held.recorded_status == "held"
    assert held.outcome == "deadline passed; no further action"
    assert ("cancelled_one", 1) not in {(item.catalyst_id, item.version) for item in shown}


def test_days_to_catalyst_buckets_from_the_fixture():
    # As-of 2026-12-01. 2027 is not a leap year, so Mar 1 is 90 days out
    # and Dec 1 is 365.
    found = _by_id("2026-12-01")
    assert found[("overdue", 1)].days_to_catalyst < 0
    assert found[("overdue", 1)].bucket == "<=30"
    assert found[("bucket30", 1)].days_to_catalyst == 30
    assert found[("bucket30", 1)].bucket == "<=30"
    assert found[("bucket31", 1)].days_to_catalyst == 31
    assert found[("bucket31", 1)].bucket == "31-90"
    assert found[("bucket90", 1)].days_to_catalyst == 90
    assert found[("bucket90", 1)].bucket == "31-90"
    assert found[("bucket91", 1)].days_to_catalyst == 91
    assert found[("bucket91", 1)].bucket == "91-365"
    assert found[("bucket365", 1)].days_to_catalyst == 365
    assert found[("bucket365", 1)].bucket == "91-365"
    assert found[("bucket366", 1)].days_to_catalyst == 366
    assert found[("bucket366", 1)].bucket == ">365"
    assert [bucket_for_days(days) for days in (30, 31, 90, 91, 365, 366)] == [
        "<=30",
        "31-90",
        "31-90",
        "91-365",
        "91-365",
        ">365",
    ]


def test_cli_lists_bucket_and_linked_etfs_for_the_asof(capsys):
    main(["--asof", "2026-11-23", "--csv", str(FIXTURE)])
    table = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    ids = [(row["catalyst_id"], row["version"]) for row in table]
    assert ("ga", "1") in ids
    assert ("ga", "2") not in ids
    assert ("later", "1") not in ids
    ga = next(row for row in table if row["catalyst_id"] == "ga")
    assert ga["bucket"] == "<=30"
    assert ga["linked_etfs"] == "REMX"
    assert ga["asof"] == "2026-11-23"
    assert "outcome" in ga
    assert ("held_one", "1") not in ids


def test_cli_include_held_prints_outcome(capsys):
    main(["--asof", "2026-12-01", "--csv", str(FIXTURE), "--include-held"])
    table = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    held = next(row for row in table if row["catalyst_id"] == "held_one")
    assert held["recorded_status"] == "held"
    assert held["outcome"] == "deadline passed; no further action"
    assert all(row["catalyst_id"] != "cancelled_one" for row in table)


def test_unknown_linked_etf_is_rejected():
    with pytest.raises(ValueError, match="ETF_CATEGORIES"):
        load_catalysts(UNKNOWN_ETF)


def test_shipped_calendar_has_both_ga_ge_sb_versions_and_only_book_etfs():
    text = DEFAULT_CSV.read_text()
    assert "/workspace" not in text
    assert "date_confidence" not in text
    rows = load_catalysts(DEFAULT_CSV)
    by_key = {(row.catalyst_id, row.version): row for row in rows}
    first = by_key[("mofcom_ga_ge_sb", 1)]
    second = by_key[("mofcom_ga_ge_sb", 2)]
    assert first.effective_date == date(2026, 11, 27)
    assert first.status == "superseded"
    assert first.superseded_by == ("mofcom_ga_ge_sb", 2)
    assert second.effective_date == date(2027, 1, 27)
    assert second.announced_date == date(2026, 11, 24)
    assert second.notice_days == 3
    assert second.status == "active"
    assert second.n_extensions == 1
    assert second.linked_etfs == ("REMX",)
    payroll = by_key[("bls_nov_payrolls", 1)]
    assert payroll.status == "held"
    assert payroll.outcome == "-6k vs ~+86-90k expected; unemployment 4.0%"
    ferc = by_key[("ferc_isone_er27_484", 1)]
    assert ferc.status == "held"
    assert ferc.outcome == "comment deadline passed; FERC has not ruled"
    assert by_key[("oracle_fq2", 1)].effective_date == date(2026, 12, 14)
    assert by_key[("spacex_tceq_construction", 1)].linked_etfs == ("XLU",)
    assert by_key[("nittobo_tglass_fukushima_start", 1)].effective_date == date(2027, 1, 1)
    assert by_key[("be_contract_falsifier", 1)].linked_names == ("BE", "GEV")
    assert by_key[("ferc_pjm_miso_comments", 1)].effective_date == date(2027, 1, 15)
    assert by_key[("taiwan_dec_monthly_sales", 1)].linked_names == (
        "3037.TW",
        "8046.TW",
        "3189.TW",
    )
    assert by_key[("skc_absolics_glass_core_qual", 1)].effective_date == date(2026, 12, 31)
    allowed = etf_universe()
    assert "REMX" in allowed
    for row in rows:
        assert set(row.linked_etfs) <= allowed
        assert row.linked_etfs
        assert "/workspace" not in row.source_path
        assert (ROOT / row.source_path).is_file()
    default_list = active_catalysts(rows, date(2026, 12, 6))
    assert all(item.recorded_status != "held" for item in default_list)
    with_held = active_catalysts(rows, date(2026, 12, 6), include_held=True)
    held_ids = {item.catalyst_id for item in with_held if item.recorded_status == "held"}
    assert "bls_nov_payrolls" in held_ids
    assert "ferc_isone_er27_484" in held_ids
    before = {
        (item.catalyst_id, item.version)
        for item in active_catalysts(rows, date(2026, 11, 23))
    }
    after = {
        (item.catalyst_id, item.version)
        for item in active_catalysts(rows, date(2026, 11, 24))
    }
    assert ("mofcom_ga_ge_sb", 1) in before
    assert ("mofcom_ga_ge_sb", 2) not in before
    assert ("mofcom_ga_ge_sb", 1) not in after
    assert ("mofcom_ga_ge_sb", 2) in after
    live = next(
        item
        for item in active_catalysts(rows, date(2026, 11, 24))
        if item.catalyst_id == "mofcom_ga_ge_sb"
    )
    assert live.bucket == "31-90"
    assert live.linked_etfs == ("REMX",)
    assert all(
        item.announced_date <= date(2026, 11, 24)
        for item in active_catalysts(rows, date(2026, 11, 24))
    )
