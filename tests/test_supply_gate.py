"""Supply-shock gate. The seed CSV is the only input — no /workspace paths."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import pandas as pd
import pytest


def _load():
    path = Path(__file__).resolve().parents[1] / "scripts" / "supply_gate.py"
    spec = importlib.util.spec_from_file_location("supply_gate_under_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def gate():
    return _load()


# Name cells from the 29 Nov 2026 screening table, in that order.
SCREENING_NAMES = [
    "MU",
    "000660.KS / 005930.KS",
    "SNDK / WDC",
    "DELL / HPE",
    "4062.T / 3037.TW / 3189.TW",
    "AVGO",
    "COHR",
    "AXTI",
    "GEV / ENR.DE",
    "EQIX / DLR",
    "CRWV",
    "ORCL",
    "NVDA",
    "VNP.TO",
    "UAMY",
    "MP",
    "LYC.AX",
    "MSFT/GOOGL/AMZN/META senior",
    "MU / GEV senior",
    "ORCL / CRWV bonds",
]

# Verdict text, bold markers removed, copied from that same table.
MARKY_VERDICTS = {
    "MU": "Pass",
    "000660.KS / 005930.KS": "Pass (partly unverified)",
    "SNDK / WDC": "Fail: spot trap",
    "DELL / HPE": "Fail on value capture",
    "4062.T / 3037.TW / 3189.TW": "Pass, watch 2028",
    "AVGO": "Pass, customer concentration",
    "COHR": "Mixed",
    "AXTI": "Fail: trap risk",
    "GEV / ENR.DE": "Pass",
    "EQIX / DLR": "Pass",
    "CRWV": "Fail: leverage trap",
    "ORCL": "Fail (credit doesn't confirm)",
    "NVDA": "Business passes; governance flag remains",
    "VNP.TO": "Pass",
    "UAMY": "Fail: spot trap",
    "MP": "Pass (contracted floor)",
    "LYC.AX": "Pass on scarcity, partly spot",
    "MSFT/GOOGL/AMZN/META senior": "Pass",
    "MU / GEV senior": "Pass",
    "ORCL / CRWV bonds": "Fail (CRWV); watch (ORCL)",
}

# Name cells from the 6 Dec 2026 screening table, in that order.
DEC6_NAMES = [
    "MU / SK hynix",
    "Ibiden / Unimicron / Nan Ya PCB",
    "Nittobo (3110.T)",
    "GEV / Siemens Energy",
    "COHR / LITE / Fujikura",
    "VNP.TO",
    "LYC.AX / MP",
    "CRWV equity",
    "SNDK",
    "BE",
    "AXTI",
    "UAMY",
]

DEC6_VERDICTS = {
    "MU / SK hynix": "Durable",
    "Ibiden / Unimicron / Nan Ya PCB": "Durable (valuation risk)",
    "Nittobo (3110.T)": "Borderline, needs pricing evidence",
    "GEV / Siemens Energy": "Durable",
    "COHR / LITE / Fujikura": "Durable",
    "VNP.TO": "Durable",
    "LYC.AX / MP": "Hybrid: MP is closer to durable; Lynas still has spot Dy/Tb exposure",
    "CRWV equity": "Trap for equity; the secured debt is the durable form",
    "SNDK": "Spot trap",
    "BE": "Hype trap until a contract is signed",
    "AXTI": "Spot trap",
    "UAMY": "Spot trap",
}


def _row(frame: pd.DataFrame, ticker: str) -> pd.Series:
    hit = frame[frame["ticker"] == ticker]
    assert len(hit) == 1, ticker
    return hit.iloc[0]


def _parse(output: str) -> dict[str, tuple[str, str, str]]:
    lines = [line for line in output.splitlines() if line.strip()]
    assert lines[0] == "ticker\tasof\tresult\treasons"
    parsed: dict[str, tuple[str, str, str]] = {}
    for line in lines[1:]:
        ticker, asof, result, reasons = line.split("\t")
        parsed[ticker] = (asof, result, reasons)
    return parsed


def test_seed_keeps_nov29_rows_and_stacks_dec6(gate):
    frame = gate.load_gate_inputs()
    assert list(frame.columns)[: len(gate.COLUMNS)] == list(gate.COLUMNS)
    for name in gate.OPTIONAL_COLUMNS:
        assert name in frame.columns
    nov29 = frame.loc[frame["gate_inputs_asof"].isin({gate.FILING_ASOF, gate.SCREENING_ASOF})]
    # Filing-dated UAMY/VNP plus the rest of the 29 Nov screen.
    assert set(nov29.loc[nov29["gate_inputs_asof"] == gate.SCREENING_ASOF, "ticker"]) == (
        set(SCREENING_NAMES) - set(gate.FILING_ASOF_TICKERS)
    )
    early = set(nov29.loc[nov29["gate_inputs_asof"] == gate.FILING_ASOF, "ticker"])
    assert early == set(gate.FILING_ASOF_TICKERS)
    for name in SCREENING_NAMES:
        row = nov29.loc[nov29["ticker"] == name].iloc[0]
        assert row["marky_verdict"] == MARKY_VERDICTS[name]
        assert row["source_path"] == gate.SOURCE_PATH
    dec6 = frame.loc[frame["gate_inputs_asof"] == gate.DEC6_ASOF]
    assert dec6["ticker"].tolist() == DEC6_NAMES
    assert dec6["marky_verdict"].tolist() == [DEC6_VERDICTS[name] for name in DEC6_NAMES]
    assert set(dec6["source_path"]) == {gate.DEC6_SOURCE_PATH}
    assert not frame["source_path"].str.contains("/workspace").any()
    allowed = gate.ALLOWED_TESTS
    for column in gate.TEST_COLUMNS:
        assert set(frame[column]).issubset(allowed)


def test_spot_share_stays_blank(gate):
    frame = gate.load_gate_inputs()
    assert frame["spot_revenue_share_est"].eq("").all()


def test_uamy_and_vnp_keep_the_unrefreshed_filing_date(gate):
    frame = gate.load_gate_inputs()
    nov = frame.loc[frame["gate_inputs_asof"] < gate.DEC6_ASOF]
    early = set(nov.loc[nov["gate_inputs_asof"] == gate.FILING_ASOF, "ticker"])
    assert early == set(gate.FILING_ASOF_TICKERS)
    rest = nov.loc[~nov["ticker"].isin(gate.FILING_ASOF_TICKERS), "gate_inputs_asof"]
    assert set(rest) == {gate.SCREENING_ASOF}


def test_spot_trap_excludes_uamy_and_sndk(gate):
    """Contracted fail and value-added not pass. Balance sheet is not the cause."""
    frame = gate.select_asof(gate.load_gate_inputs(), "2026-11-30")
    sndk = _row(frame, "SNDK / WDC")
    uamy = _row(frame, "UAMY")
    assert sndk["ticker"].startswith("SNDK")
    for row in (uamy, sndk):
        assert row["contracted_test"] == "fail"
        assert row["value_added_test"] != "pass"
        assert row["balance_sheet_credit_test"] != "fail"
        assert row["marky_verdict"] == "Fail: spot trap"
        assert gate.exclusion_reasons(row) == (gate.SPOT_TRAP,)
        assert gate.gate_result(row) == "fail"


def test_leverage_or_credit_excludes_crwv(gate):
    """Credit fails while the contracted test does not, so only the second rule fires."""
    row = _row(gate.select_asof(gate.load_gate_inputs(), "2026-11-30"), "CRWV")
    assert row["balance_sheet_credit_test"] == "fail"
    assert row["contracted_test"] != "fail"
    assert row["marky_verdict"] == "Fail: leverage trap"
    assert row["gate_inputs_asof"] == gate.SCREENING_ASOF
    assert gate.exclusion_reasons(row) == (gate.LEVERAGE_OR_CREDIT,)
    assert gate.gate_result(row) == "fail"


def test_mu_and_vnp_pass(gate):
    frame = gate.select_asof(gate.load_gate_inputs(), "2026-11-30")
    mu = _row(frame, "MU")
    vnp = _row(frame, "VNP.TO")
    assert mu["gate_inputs_asof"] == gate.SCREENING_ASOF
    assert vnp["gate_inputs_asof"] == gate.FILING_ASOF
    for row in (mu, vnp):
        assert row["contracted_test"] == "pass"
        assert row["moat_test"] == "pass"
        assert row["value_added_test"] == "pass"
        assert row["balance_sheet_credit_test"] == "pass"
        assert row["marky_verdict"] == "Pass"
        assert gate.exclusion_reasons(row) == ()
        assert gate.gate_result(row) == "pass"


def test_both_rules_fail_the_orcl_crwv_bond_row(gate):
    row = _row(gate.select_asof(gate.load_gate_inputs(), "2026-11-30"), "ORCL / CRWV bonds")
    assert row["contracted_test"] == "fail"
    assert row["value_added_test"] != "pass"
    assert row["balance_sheet_credit_test"] == "fail"
    assert gate.exclusion_reasons(row) == (gate.SPOT_TRAP, gate.LEVERAGE_OR_CREDIT)
    assert gate.gate_result(row) == "fail"


def test_asof_2026_11_30_returns_nov29_screen(gate, capsys):
    assert gate.main(["--asof", "2026-11-30"]) == 0
    printed = _parse(capsys.readouterr().out)
    assert list(printed) == SCREENING_NAMES
    assert printed["MU"] == (gate.SCREENING_ASOF, "pass", "")
    assert printed["VNP.TO"] == (gate.FILING_ASOF, "pass", "")
    assert printed["SNDK / WDC"] == (gate.SCREENING_ASOF, "fail", gate.SPOT_TRAP)
    assert printed["UAMY"] == (gate.FILING_ASOF, "fail", gate.SPOT_TRAP)
    assert printed["CRWV"] == (gate.SCREENING_ASOF, "fail", gate.LEVERAGE_OR_CREDIT)
    assert "MU / SK hynix" not in printed
    assert "BE" not in printed


def test_asof_2026_12_06_and_default_use_dec6_rows(gate, capsys):
    assert gate.main(["--asof", "2026-12-06"]) == 0
    asof_printed = _parse(capsys.readouterr().out)
    assert gate.main([]) == 0
    default_printed = _parse(capsys.readouterr().out)
    assert asof_printed == default_printed
    for name in DEC6_NAMES:
        assert name in asof_printed
        assert asof_printed[name][0] == gate.DEC6_ASOF
    # Nov 29-only names remain available as their own tickers.
    assert asof_printed["MU"] == (gate.SCREENING_ASOF, "pass", "")
    assert asof_printed["AVGO"][0] == gate.SCREENING_ASOF
    assert asof_printed["VNP.TO"][0] == gate.DEC6_ASOF
    assert asof_printed["UAMY"][0] == gate.DEC6_ASOF
    assert asof_printed["AXTI"][0] == gate.DEC6_ASOF


def test_dec6_sndk_like_spot_trap_still_fails_via_nov29_row(gate):
    """Existing exclusion behavior is unchanged for the Nov 29 SNDK / WDC seed."""
    frame = gate.select_asof(gate.load_gate_inputs(), "2026-11-30")
    sndk = _row(frame, "SNDK / WDC")
    assert gate.exclusion_reasons(sndk) == (gate.SPOT_TRAP,)
    assert gate.gate_result(sndk) == "fail"


def test_dec6_axti_and_uamy_still_hit_spot_trap(gate):
    frame = gate.select_asof(gate.load_gate_inputs(), gate.DEC6_ASOF)
    for ticker in ("AXTI", "UAMY"):
        row = _row(frame, ticker)
        assert row["gate_inputs_asof"] == gate.DEC6_ASOF
        assert row["marky_verdict"] == "Spot trap"
        assert gate.exclusion_reasons(row) == (gate.SPOT_TRAP,)
        assert gate.gate_result(row) == "fail"


def test_be_permit_only_is_not_newly_excluded(gate):
    """No hype_trap / permit-only exclusion in this PR; BE still passes the gate."""
    row = _row(gate.select_asof(gate.load_gate_inputs(), gate.DEC6_ASOF), "BE")
    assert row["contract_status"] == "permit_only"
    assert row["marky_verdict"] == "Hype trap until a contract is signed"
    assert gate.exclusion_reasons(row) == ()
    assert gate.gate_result(row) == "pass"
    source = Path(__file__).resolve().parents[1].joinpath("scripts", "supply_gate.py").read_text()
    assert "hype_trap" not in source
    assert "pass_count" not in source
    assert "durable when" not in source.lower()


def test_optional_columns_do_not_change_gate_result(gate):
    frame = gate.select_asof(gate.load_gate_inputs(), gate.DEC6_ASOF)
    be = _row(frame, "BE")
    mu = _row(frame, "MU / SK hynix")
    assert be["reported_numbers_test"] == "fail"
    assert mu["reported_numbers_test"] == "pass"
    assert gate.gate_result(be) == "pass"
    assert gate.gate_result(mu) == "pass"
    assert gate.TEST_COLUMNS == (
        "contracted_test",
        "moat_test",
        "value_added_test",
        "balance_sheet_credit_test",
    )


def test_cli_prints_pass_fail_for_the_five_names(gate, capsys):
    assert gate.main(["--asof", "2026-11-30"]) == 0
    printed = _parse(capsys.readouterr().out)
    assert printed["MU"][1] == "pass"
    assert printed["VNP.TO"][1] == "pass"
    assert printed["SNDK / WDC"] == (gate.SCREENING_ASOF, "fail", gate.SPOT_TRAP)
    assert printed["UAMY"] == (gate.FILING_ASOF, "fail", gate.SPOT_TRAP)
    assert printed["CRWV"] == (gate.SCREENING_ASOF, "fail", gate.LEVERAGE_OR_CREDIT)
    assert list(printed) == SCREENING_NAMES


def test_script_does_not_import_the_scorer():
    source = Path(__file__).resolve().parents[1].joinpath("scripts", "supply_gate.py").read_text()
    imported: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    joined = " ".join(imported)
    assert "fund_scorer" not in joined
    assert "supabase" not in joined
    assert "databento" not in joined
