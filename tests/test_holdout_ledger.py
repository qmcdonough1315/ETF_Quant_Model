"""HOLD_OUT usage ledger: append-only log + assumption diffs (tmp_path only)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from modules.holdout_ledger import (
    LEDGER_COLUMNS,
    append_holdout_row,
    diff_assumptions,
    holdout_view_count,
    maybe_append_from_pack,
    read_ledger_rows,
)
from modules.research_card import build_card_envelope, research_assumptions

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _load_fixture(run_id: str) -> dict:
    path = FIXTURES / f"holdout_assumptions_{run_id}.json"
    return json.loads(path.read_text())


def test_diff_assumptions_dec2_to_dec3_hero_knobs():
    dec2 = _load_fixture("20261202T232323Z")["assumptions"]
    dec3 = _load_fixture("20261203T183322Z")["assumptions"]
    changed = diff_assumptions(dec2, dec3)
    assert "options_ivr_entry_min" in changed
    assert "30.0" in changed
    assert "book_mix_mode" in changed
    assert "vix_schedule" in changed
    assert "exit_rule" in changed
    assert "signal_with_confirmation" in changed
    assert "tax_scenario" in changed
    assert "federal_only" in changed
    # Prose notes are not knobs.
    assert "Allocator view" not in changed


def test_append_is_append_only_and_counts_views(tmp_path: Path):
    ledger = tmp_path / "holdout_ledger.csv"
    dec2 = _load_fixture("20261202T232323Z")
    dec3 = _load_fixture("20261203T183322Z")

    r1 = append_holdout_row(
        ledger,
        run_id=dec2["run_id"],
        generated_at=dec2["generated_at"],
        assumptions=dec2["assumptions"],
        pr_numbers="",
        note="baseline archive",
    )
    assert r1["holdout_view_count"] == 1
    assert r1["row"]["knobs_changed"] == ""

    first_text = ledger.read_text()

    r2 = append_holdout_row(
        ledger,
        run_id=dec3["run_id"],
        generated_at=dec3["generated_at"],
        assumptions=dec3["assumptions"],
        pr_numbers="69,76",
        note="post-knob pack",
    )
    assert r2["holdout_view_count"] == 2
    assert "options_ivr_entry_min" in r2["row"]["knobs_changed"]
    assert r2["row"]["pr_numbers"] == "69,76"

    # Earlier row bytes remain as a prefix (append-only).
    assert ledger.read_text().startswith(first_text.rstrip() + "\n") or ledger.read_text().startswith(
        first_text
    )
    rows = read_ledger_rows(ledger)
    assert [row["run_id"] for row in rows] == [
        "20261202T232323Z",
        "20261203T183322Z",
    ]
    assert list(rows[0].keys()) == list(LEDGER_COLUMNS)


def test_maybe_append_only_when_hold_out_in_pack(tmp_path: Path):
    ledger = tmp_path / "holdout_ledger.csv"
    card = build_card_envelope(
        [{"period_id": "COVID"}],
        assumptions=research_assumptions(cost_bps_one_way=5.0),
        run_id="TESTCOVID1",
    )
    assert (
        maybe_append_from_pack(
            card, ["COVID"], ledger_path=ledger, note="no holdout"
        )
        is None
    )
    assert not ledger.exists()

    card_h = build_card_envelope(
        [{"period_id": "HOLD_OUT"}],
        assumptions=research_assumptions(cost_bps_one_way=5.0),
        run_id="TESTHOLDOUT1",
    )
    result = maybe_append_from_pack(
        card_h,
        ["FULL", "HOLD_OUT"],
        ledger_path=ledger,
        pr_numbers=["99"],
        note="viewed",
    )
    assert result is not None
    assert result["holdout_view_count"] == 1
    assert holdout_view_count(ledger) == 1
    with ledger.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert rows[0]["run_id"] == "TESTHOLDOUT1"
    assert rows[0]["pr_numbers"] == "99"
    assert rows[0]["holdout_viewed"] == "true"


def test_backfill_fixtures_round_trip_matches_expected_keys(tmp_path: Path):
    """Seed the two archived run_ids from fixtures (no quirk_macro_web_dev fetch)."""
    ledger = tmp_path / "holdout_ledger.csv"
    for run_id, prs, note in (
        (
            "20261202T232323Z",
            "",
            "Archived Dec 2 hero matrix",
        ),
        (
            "20261203T183322Z",
            "69,70,71,72,73,74,75,76",
            "Archived Dec 3 hero",
        ),
    ):
        payload = _load_fixture(run_id)
        append_holdout_row(
            ledger,
            run_id=payload["run_id"],
            generated_at=payload["generated_at"],
            assumptions=payload["assumptions"],
            pr_numbers=prs,
            note=note,
        )
    assert holdout_view_count(ledger) == 2
    rows = read_ledger_rows(ledger)
    assert rows[1]["knobs_changed"]
    for key in (
        "options_ivr_entry_min",
        "book_mix_mode",
        "exit_rule",
        "tax_scenario",
        "regime_gate",
    ):
        assert key in rows[1]["knobs_changed"]
