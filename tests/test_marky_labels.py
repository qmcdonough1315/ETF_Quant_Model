"""Marky score history, legs, rolls, and forward excess returns.

Fixtures under tests/fixtures/ are copies of the 22 Nov, 29 Nov, and 6 Dec 2026
scorecards and the 6 Dec watchlist. This file does not open a /workspace path.
"""

from __future__ import annotations

import csv
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from scripts.marky_labels import (
    DEFAULT_REPORTS,
    DEFAULT_WATCHLIST,
    HISTORY_COLUMNS,
    LABEL_COLUMNS,
    Label,
    apply_roll,
    attach_returns,
    build_labels,
    currency_for_ticker,
    history_csv,
    labels_csv,
    main,
    parse_horizon_date,
    parse_scorecard_text,
    parse_scorecards,
    parse_watchlist,
    split_legs,
    split_legs_with_unpriced,
    status_ordinal,
)

ROOT = Path(__file__).resolve().parents[1]
WEEKLY = Path(__file__).resolve().parent / "fixtures" / "marky_weekly"
WATCHLIST = Path(__file__).resolve().parent / "fixtures" / "watchlist-scored-2026-12-06.md"
SHIPPED_HISTORY = ROOT / "data" / "supply_shock" / "marky_status_history.csv"
SHIPPED_LABELS = ROOT / "data" / "supply_shock" / "marky_labels.csv"

# First clause of the status cell. "not falsified" does not flip the score.
EXPECTED_ORDINAL = {
    ("T1", "2026-11-22"): -1,
    ("T2", "2026-11-22"): 0,
    ("T3", "2026-11-22"): -1,
    ("T4", "2026-11-22"): -1,
    ("T5", "2026-11-22"): 1,
    ("T6", "2026-11-22"): -1,
    ("T7", "2026-11-22"): 1,
    ("T8", "2026-11-22"): 1,
    ("T1", "2026-11-29"): -1,
    ("T2", "2026-11-29"): 1,
    ("T3", "2026-11-29"): -1,
    ("T4", "2026-11-29"): -1,
    ("T5", "2026-11-29"): -1,
    ("T6", "2026-11-29"): 1,
    ("T7", "2026-11-29"): 1,
    ("T8", "2026-11-29"): 1,
    ("T9", "2026-11-29"): -1,
    ("T10", "2026-11-29"): 0,
    ("T1", "2026-12-06"): 1,
    ("T2", "2026-12-06"): 1,
    ("T3", "2026-12-06"): 1,
    ("T4", "2026-12-06"): 1,
    ("T5", "2026-12-06"): -1,
    ("T6", "2026-12-06"): 1,
    ("T7", "2026-12-06"): 1,
    ("T8", "2026-12-06"): 1,
    ("T9", "2026-12-06"): -1,
    ("T10", "2026-12-06"): -1,
    ("T11", "2026-12-06"): 1,
    ("T12", "2026-12-06"): 1,
}


def _scores():
    return parse_scorecards(WEEKLY)


def _labels():
    return build_labels(_scores(), parse_watchlist(WATCHLIST))


def _labels_with_roll():
    return apply_roll(_labels(), "T6:2027-01-27")


def _by_score():
    return {(row.thesis_id, row.scored_on.isoformat()): row for row in _scores()}


def test_fixtures_are_repo_copies_and_this_file_does_not_open_workspace():
    assert WEEKLY.is_dir()
    assert "fixtures" in WEEKLY.parts
    names = sorted(path.name for path in WEEKLY.glob("*.md"))
    assert names == ["2026-11-22.md", "2026-11-29.md", "2026-12-06.md"]
    for path in list(WEEKLY.glob("*.md")) + [WATCHLIST]:
        text = path.read_text(encoding="utf-8")
        assert "/workspace" not in text
        assert "| T6 |" in text or "T6:" in text
    # Defaults name the live notes. This test never opens those paths.
    assert str(DEFAULT_REPORTS) == "/workspace/markets/weekly"
    assert str(DEFAULT_WATCHLIST) == "/workspace/markets/watchlist.md"
    assert not WEEKLY.is_relative_to("/workspace")
    assert not WATCHLIST.is_relative_to("/workspace")


def test_history_has_one_row_per_thesis_and_score_date():
    rows = _scores()
    keys = [(row.thesis_id, row.scored_on.isoformat()) for row in rows]
    assert len(keys) == len(set(keys)) == 30
    assert set(keys) == set(EXPECTED_ORDINAL)
    found = {(row.thesis_id, row.scored_on.isoformat()): row.status_ordinal for row in rows}
    assert found == EXPECTED_ORDINAL
    raw = {key: row.status_raw for key, row in _by_score().items()}
    assert raw[("T1", "2026-11-22")] == "Not working (not falsified)"
    assert raw[("T2", "2026-11-22")] == "Too early"
    assert raw[("T5", "2026-11-22")] == "Working (relative)"
    assert raw[("T6", "2026-11-22")] == "Not working / too early"
    assert raw[("T5", "2026-11-29")] == "Not working (relative)"
    assert raw[("T6", "2026-11-29")] == "Working"
    assert raw[("T10", "2026-11-29")] == "Too early"
    t6_first = _by_score()[("T6", "2026-11-22")]
    t6_second = _by_score()[("T6", "2026-11-29")]
    assert t6_first.note.startswith("One risk-off day. Cliff is 27 Nov; falsifier watch")
    assert "VNP" in t6_first.note
    assert t6_second.note.startswith(
        "~11-pt spread. The cliff moved to 27 Jan [1][28]; thesis rolls to that date"
    )
    dec = {(row.thesis_id, row.scored_on.isoformat()) for row in rows if row.scored_on == date(2026, 12, 6)}
    assert dec == {
        (f"T{n}", "2026-12-06") for n in range(1, 13)
    }


def test_ordinal_map_covers_falsified_without_treating_not_falsified_as_one():
    assert status_ordinal("**Falsified**") == -2
    assert status_ordinal("Working") == 1
    assert status_ordinal("Too early") == 0
    assert status_ordinal("Not working") == -1
    assert status_ordinal("Not working (not falsified)") == -1
    text = (
        "| # | Thesis | Move vs entry | Status | Reason |\n"
        "|---|---|---|---|---|\n"
        "| T4 | Power | flat | **Falsified** | Cancellations confirmed |\n"
    )
    rows = parse_scorecard_text(text, date(2026, 12, 6), "inline")
    assert len(rows) == 1
    assert rows[0].status_raw == "Falsified"
    assert rows[0].status_ordinal == -2
    assert rows[0].note == "Cancellations confirmed | flat"
    assert status_ordinal("open") == 0
    assert status_ordinal("not working, at the falsifier") == -1


def test_dec_6_scorecard_parses_thesis_result_status_rows():
    path = WEEKLY / "2026-12-06.md"
    rows = parse_scorecard_text(path.read_text(encoding="utf-8"), date(2026, 12, 6), str(path))
    assert len(rows) == 12
    by_id = {row.thesis_id: row for row in rows}
    assert by_id["T3"].status_ordinal == 1
    assert by_id["T5"].status_ordinal == -1
    assert by_id["T9"].status_ordinal == -1
    assert by_id["T10"].status_ordinal == -1
    assert by_id["T1"].thesis_name == "Contracted HBM mispriced"
    assert by_id["T5"].note.startswith("EQIX")


def test_scorecard_report_with_zero_rows_raises(tmp_path):
    path = tmp_path / "2026-12-01.md"
    path.write_text(
        "## Last week's scorecard\n\n| Thesis | Result | Status |\n|---|---|---|\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="yielded zero rows"):
        parse_scorecards(tmp_path)


def test_watchlist_legs_opened_dates_and_entry_prices():
    items = {item.thesis_id: item for item in parse_watchlist(WATCHLIST)}
    assert items["T1"].opened == date(2026, 11, 20)
    assert items["T1"].long_legs == ("MU", "000660.KS")
    assert items["T1"].short_legs == ()
    assert items["T1"].entry == "MU=690.44;000660.KS=1113000"
    assert items["T2"].long_legs == ("4062.T", "3037.TW", "3189.TW")
    assert items["T2"].entry == "4062.T=4672;3037.TW=537;3189.TW=470"
    assert items["T3"].long_legs == ("LITE", "COHR")
    assert items["T3"].short_legs == ("AXTI",)
    assert items["T3"].entry == "LITE=535.15;COHR=214.94;AXTI=34.84"
    assert items["T5"].long_legs == ("EQIX", "DLR")
    assert items["T5"].short_legs == ("CRWV",)
    assert items["T6"].opened == date(2026, 11, 20)
    assert items["T6"].long_legs == ("VNP.TO",)
    assert items["T6"].short_legs == ("UAMY",)
    assert items["T6"].entry == "VNP.TO=31.79;UAMY=2.38"
    assert items["T7"].long_legs == ("LQD",)
    assert items["T7"].short_legs == ("HYG",)
    assert items["T7"].unpriced_legs == ("MSFT", "GOOGL", "META", "ORCL", "CRWV")
    assert items["T7"].entry == "LQD=103.08;HYG=76.53"
    assert items["T9"].long_legs == ("SHY", "IEF")
    assert items["T9"].short_legs == ("TLT",)
    assert items["T9"].unpriced_legs == ()
    assert "2Y/5Y" in items["T9"].instruments
    assert items["T10"].opened == date(2026, 11, 22)
    assert items["T10"].long_legs == ("MU",)
    assert items["T10"].short_legs == ("SNDK",)
    assert items["T11"].opened == date(2026, 11, 29)
    assert items["T11"].long_legs == ("MU", "GEV", "NVDA")
    assert items["T11"].short_legs == ("ORCL", "CRWV")
    assert items["T11"].unpriced_legs == ()
    assert items["T12"].long_legs == ("LYC.AX", "MP")
    assert items["T12"].short_legs == ()
    assert items["T12"].entry == "LYC.AX=13.60;MP=35.81"
    assert "328" not in items["T12"].entry
    assert items["T13"].opened == date(2026, 12, 6)
    assert items["T13"].long_legs == ("8046.TW", "3110.T")
    assert items["T14"].short_legs == ("BE",)
    assert items["T14"].long_legs == ("GEV",)
    assert split_legs("LITE, COHR vs AXTI") == (("LITE", "COHR"), ("AXTI",))
    assert split_legs("MU, 000660.KS") == (("MU", "000660.KS"), ())
    assert currency_for_ticker("4062.T") == "JPY"
    assert currency_for_ticker("3037.TW") == "TWD"
    assert currency_for_ticker("000660.KS") == "KRW"
    assert currency_for_ticker("ENR.DE") == "EUR"
    assert currency_for_ticker("VNP.TO") == "CAD"
    assert currency_for_ticker("LYC.AX") == "AUD"
    assert currency_for_ticker("MU") == "USD"


def test_original_horizon_stays_on_the_first_wording():
    labels = {label.thesis_id: label for label in _labels()}
    # 29 Nov says the cliff moved to 27 Jan. That note does not rewrite T6.
    assert labels["T6"].horizon_end == date(2026, 11, 27)
    assert labels["T6"].closed_on is None
    assert "T6r1" not in labels
    assert labels["T10"].horizon_end == date(2026, 12, 17)
    assert labels["T12"].horizon_end == date(2027, 1, 10)
    assert labels["T1"].horizon_end is None
    assert parse_horizon_date("into 10 Jan", date(2026, 11, 29)) == date(2027, 1, 10)
    assert parse_horizon_date("at 27 Nov", date(2026, 11, 29)) == date(2026, 11, 27)
    assert parse_horizon_date("rolls to 27 Jan 2027", date(2026, 11, 20)) == date(2027, 1, 27)


def test_roll_closes_t6_on_the_original_date_and_opens_t6r1():
    scores = _scores()
    rolled = apply_roll(_labels(), "T6:2027-01-27")
    labels = {label.thesis_id: label for label in rolled}
    original = labels["T6"]
    child = labels["T6r1"]
    assert original.closed_on == date(2026, 11, 27)
    assert original.horizon_end == date(2026, 11, 27)
    assert original.linked_to == ""
    assert child.linked_to == "T6"
    assert child.closed_on is None
    assert child.horizon_end == date(2027, 1, 27)
    assert child.entry == original.entry == "VNP.TO=31.79;UAMY=2.38"
    assert child.opened == original.opened == date(2026, 11, 20)
    assert child.long_legs == original.long_legs == ("VNP.TO",)
    assert child.short_legs == original.short_legs == ("UAMY",)
    assert [label.thesis_id for label in rolled].index("T6r1") == (
        [label.thesis_id for label in rolled].index("T6") + 1
    )
    # The first label is not restated under the new id.
    assert [row.thesis_id for row in scores if row.thesis_id.startswith("T6")] == [
        "T6",
        "T6",
        "T6",
    ]
    history = list(csv.DictReader(history_csv(scores).splitlines()))
    assert all(row["thesis_id"] != "T6r1" for row in history)
    with pytest.raises(ValueError, match="already closed"):
        apply_roll(rolled, "T6:2027-02-01")


def _panel() -> tuple[pd.DataFrame, date, date, date]:
    opened = date(2026, 11, 20)
    entry = date(2026, 11, 21)
    index = pd.date_range(entry.isoformat(), "2027-06-01", freq="D")
    prices = pd.DataFrame(
        {
            "VNP.TO": 100.0,
            "UAMY": 100.0,
            "VOO": 100.0,
            "MU": 100.0,
            # Flat CAD keeps the VNP.TO excess math identical to local currency.
            "CADUSD=X": 1.0,
        },
        index=index,
    )
    h4 = entry + timedelta(weeks=4)
    h13 = entry + timedelta(weeks=13)
    h26 = entry + timedelta(weeks=26)
    prices.loc[pd.Timestamp(h4), "VNP.TO"] = 110.0
    prices.loc[pd.Timestamp(h4), "MU"] = 90.0
    prices.loc[pd.Timestamp(h4), "VOO"] = 105.0
    return prices, h4, h13, h26


def test_forward_excess_vs_voo_is_blank_when_the_horizon_has_not_elapsed():
    prices, h4, h13, h26 = _panel()
    label = Label(
        thesis_id="T6",
        linked_to="",
        opened=date(2026, 11, 20),
        closed_on=None,
        horizon_end=date(2026, 11, 27),
        instruments="VNP.TO vs UAMY",
        long_legs=("VNP.TO",),
        short_legs=("UAMY",),
        entry="VNP.TO=31.79;UAMY=2.38",
    )
    long_only = Label(
        thesis_id="T1",
        linked_to="",
        opened=date(2026, 11, 20),
        closed_on=None,
        horizon_end=None,
        instruments="MU",
        long_legs=("MU",),
        short_legs=(),
        entry="MU=690.44",
    )
    too_soon = attach_returns([label, long_only], prices, h4 - timedelta(days=1))
    assert too_soon[0].entry_session == date(2026, 11, 21)
    assert too_soon[0].excess_4w is None
    assert too_soon[0].excess_13w is None
    assert too_soon[0].excess_26w is None
    assert too_soon[1].excess_4w is None
    on_4w = attach_returns([label, long_only], prices, h4)
    # Long +10%, short 0%, VOO +5% → excess 0.05. Long-only MU −10% vs VOO +5%.
    assert on_4w[0].excess_4w == pytest.approx(0.05)
    assert on_4w[0].partial is False
    assert on_4w[0].excess_13w is None
    assert on_4w[0].excess_26w is None
    assert on_4w[1].excess_4w == pytest.approx(-0.10 / 1.0 - 0.05)
    assert on_4w[1].excess_13w is None
    # The 13-week date is in the calendar, but that close is not in the frame.
    trimmed = prices.loc[: pd.Timestamp(h13 - timedelta(days=1))]
    missing_close = attach_returns([label], trimmed, h26)[0]
    assert missing_close.excess_4w == pytest.approx(0.05)
    assert missing_close.excess_13w is None
    assert missing_close.excess_26w is None
    table = list(csv.DictReader(labels_csv(too_soon).splitlines()))
    assert list(table[0]) == list(LABEL_COLUMNS)
    assert table[0]["excess_4w"] == ""
    assert table[0]["excess_13w"] == ""
    assert table[0]["excess_26w"] == ""
    assert table[0]["partial"] == ""


def test_usd_conversion_uses_fx_for_jpy_leg():
    entry = date(2026, 11, 21)
    h4 = entry + timedelta(weeks=4)
    index = pd.date_range(entry.isoformat(), h4.isoformat(), freq="D")
    prices = pd.DataFrame(
        {
            "4062.T": 1000.0,
            "JPYUSD=X": 0.0060,
            "VOO": 100.0,
        },
        index=index,
    )
    prices.loc[pd.Timestamp(h4), "4062.T"] = 1100.0
    prices.loc[pd.Timestamp(h4), "JPYUSD=X"] = 0.0066
    prices.loc[pd.Timestamp(h4), "VOO"] = 100.0
    label = Label(
        thesis_id="T2",
        linked_to="",
        opened=date(2026, 11, 20),
        closed_on=None,
        horizon_end=None,
        instruments="4062.T",
        long_legs=("4062.T",),
        short_legs=(),
        entry="4062.T=4672",
    )
    usd = attach_returns([label], prices, h4)[0]
    # Local +10%, JPYUSD +10% → USD +21%; VOO flat → excess 0.21.
    assert usd.excess_4w == pytest.approx(1.1 * 1.1 - 1.0)
    assert usd.partial is False
    local = attach_returns([label], prices, h4, local_currency=True)[0]
    assert local.excess_4w == pytest.approx(0.10)


def test_bond_thesis_keeps_only_etf_proxies_and_records_unpriced_legs():
    instruments = "MSFT/GOOGL/META bonds, LQD vs ORCL/CRWV bonds, HYG"
    longs, shorts, unpriced = split_legs_with_unpriced(instruments)
    assert longs == ("LQD",)
    assert shorts == ("HYG",)
    assert unpriced == ("MSFT", "GOOGL", "META", "ORCL", "CRWV")
    assert split_legs(instruments) == (("LQD",), ("HYG",))
    # Equity relative thesis mentions bonds in the name cell, not instruments.
    equity = "Long MU, GEV, NVDA vs ORCL, CRWV (equal-weight, relative)"
    assert split_legs_with_unpriced(equity) == (
        ("MU", "GEV", "NVDA"),
        ("ORCL", "CRWV"),
        (),
    )
    labels = {label.thesis_id: label for label in _labels()}
    assert labels["T7"].long_legs == ("LQD",)
    assert labels["T7"].short_legs == ("HYG",)
    assert labels["T7"].unpriced_legs == ("MSFT", "GOOGL", "META", "ORCL", "CRWV")
    row = next(
        row
        for row in csv.DictReader(labels_csv(_labels_with_roll()).splitlines())
        if row["thesis_id"] == "T7"
    )
    assert row["long_legs"] == "LQD"
    assert row["short_legs"] == "HYG"
    assert row["unpriced_legs"] == "MSFT;GOOGL;META;ORCL;CRWV"


def test_missing_leg_leaves_excess_blank_and_sets_partial():
    prices, h4, _h13, _h26 = _panel()
    label = Label(
        thesis_id="TX",
        linked_to="",
        opened=date(2026, 11, 20),
        closed_on=None,
        horizon_end=None,
        instruments="MU, MISSING",
        long_legs=("MU", "MISSING"),
        short_legs=(),
        entry="MU=690.44",
    )
    attached = attach_returns([label], prices, h4)[0]
    # Old behaviour would average MU alone (−10% − 5% VOO). Now blank + partial.
    assert attached.excess_4w is None
    assert attached.partial is True
    row = list(csv.DictReader(labels_csv([attached]).splitlines()))[0]
    assert row["excess_4w"] == ""
    assert row["partial"] == "true"


def test_rolled_label_keeps_the_same_entry_session():
    prices, h4, _h13, _h26 = _panel()
    rolled = apply_roll(_labels(), "T6:2027-01-27")
    attached = {
        label.thesis_id: label
        for label in attach_returns(rolled, prices, h4)
    }
    assert attached["T6"].entry_session == attached["T6r1"].entry_session
    assert attached["T6"].entry == attached["T6r1"].entry
    assert attached["T6"].excess_4w == pytest.approx(attached["T6r1"].excess_4w)
    assert attached["T6"].excess_13w is None
    assert attached["T6r1"].excess_13w is None
    assert attached["T6"].closed_on == date(2026, 11, 27)
    assert attached["T6r1"].horizon_end == date(2027, 1, 27)


def test_cli_override_writes_csv_and_does_not_download(tmp_path, monkeypatch, capsys):
    def boom(*_args, **_kwargs):
        raise AssertionError("yfinance should not be called with --no-prices")

    monkeypatch.setattr("scripts.marky_labels.fetch_closes", boom)
    history_path = tmp_path / "marky_status_history.csv"
    labels_path = tmp_path / "marky_labels.csv"
    main(
        [
            "--reports",
            str(WEEKLY),
            "--watchlist",
            str(WATCHLIST),
            "--output",
            str(history_path),
            "--labels",
            str(labels_path),
            "--as-of",
            "2026-11-30",
            "--no-prices",
            "--roll",
            "T6:2027-01-27",
        ]
    )
    history = list(csv.DictReader(history_path.read_text(encoding="utf-8").splitlines()))
    labels = list(csv.DictReader(labels_path.read_text(encoding="utf-8").splitlines()))
    assert list(history[0]) == list(HISTORY_COLUMNS)
    assert len(history) == 30
    assert all(row["thesis_id"] != "T6r1" for row in history)
    t6_rows = [row for row in history if row["thesis_id"] == "T6"]
    assert [row["scored_on"] for row in t6_rows] == [
        "2026-11-22",
        "2026-11-29",
        "2026-12-06",
    ]
    assert [row["status_ordinal"] for row in t6_rows] == ["-1", "1", "1"]
    by_id = {row["thesis_id"]: row for row in labels}
    assert list(labels[0]) == list(LABEL_COLUMNS)
    assert by_id["T6"]["closed_on"] == "2026-11-27"
    assert by_id["T6"]["horizon_end"] == "2026-11-27"
    assert by_id["T6r1"]["horizon_end"] == "2027-01-27"
    assert by_id["T6r1"]["entry"] == by_id["T6"]["entry"] == "VNP.TO=31.79;UAMY=2.38"
    assert by_id["T6r1"]["linked_to"] == "T6"
    assert by_id["T6r1"]["long_legs"] == "VNP.TO"
    assert by_id["T6r1"]["short_legs"] == "UAMY"
    assert by_id["T7"]["long_legs"] == "LQD"
    assert by_id["T7"]["short_legs"] == "HYG"
    assert by_id["T7"]["unpriced_legs"] == "MSFT;GOOGL;META;ORCL;CRWV"
    assert by_id["T6"]["excess_4w"] == ""
    assert by_id["T6r1"]["excess_4w"] == ""
    assert by_id["T6r1"]["excess_26w"] == ""
    assert by_id["T6"]["partial"] == ""
    assert "T6r1" in capsys.readouterr().out
    assert "/workspace" not in history_path.read_text(encoding="utf-8")


def test_shipped_history_matches_the_fixture_scorecards():
    assert SHIPPED_HISTORY.is_file()
    shipped = SHIPPED_HISTORY.read_text(encoding="utf-8")
    assert shipped == history_csv(_scores())
    assert "/workspace" not in shipped
    labels = SHIPPED_LABELS.read_text(encoding="utf-8")
    assert labels == labels_csv(_labels_with_roll())
    assert "T6r1" in labels
    assert "T13" in labels and "T14" in labels
    table = list(csv.DictReader(labels.splitlines()))
    assert table
    assert list(table[0]) == list(LABEL_COLUMNS)
    by_id = {row["thesis_id"]: row for row in table}
    assert by_id["T6"]["closed_on"] == "2026-11-27"
    assert by_id["T6r1"]["closed_on"] == ""
    assert by_id["T7"]["long_legs"] == "LQD"
    assert by_id["T7"]["unpriced_legs"] == "MSFT;GOOGL;META;ORCL;CRWV"
    for row in table:
        assert row["excess_4w"] == ""
        assert row["excess_13w"] == ""
        assert row["excess_26w"] == ""
        assert row["partial"] == ""
