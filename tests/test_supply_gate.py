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


def _row(frame: pd.DataFrame, ticker: str) -> pd.Series:
    hit = frame[frame["ticker"] == ticker]
    assert len(hit) == 1, ticker
    return hit.iloc[0]


def _parse(output: str) -> dict[str, tuple[str, str]]:
    lines = [line for line in output.splitlines() if line.strip()]
    assert lines[0] == "ticker\tresult\treasons"
    parsed: dict[str, tuple[str, str]] = {}
    for line in lines[1:]:
        ticker, result, reasons = line.split("\t")
        parsed[ticker] = (result, reasons)
    return parsed


def test_seed_is_the_screening_table_in_order(gate):
    frame = gate.load_gate_inputs()
    assert list(frame.columns) == list(gate.COLUMNS)
    assert frame["ticker"].tolist() == SCREENING_NAMES
    assert frame["marky_verdict"].tolist() == [MARKY_VERDICTS[name] for name in SCREENING_NAMES]
    assert set(frame["source_path"]) == {gate.SOURCE_PATH}
    assert not frame["source_path"].str.contains("/workspace").any()
    allowed = gate.ALLOWED_TESTS
    for column in gate.TEST_COLUMNS:
        assert set(frame[column]).issubset(allowed)


def test_spot_share_stays_blank(gate):
    frame = gate.load_gate_inputs()
    assert frame["spot_revenue_share_est"].eq("").all()


def test_uamy_and_vnp_keep_the_unrefreshed_filing_date(gate):
    frame = gate.load_gate_inputs()
    early = set(frame.loc[frame["gate_inputs_asof"] == gate.FILING_ASOF, "ticker"])
    assert early == set(gate.FILING_ASOF_TICKERS)
    rest = frame.loc[~frame["ticker"].isin(gate.FILING_ASOF_TICKERS), "gate_inputs_asof"]
    assert set(rest) == {gate.SCREENING_ASOF}


def test_spot_trap_excludes_uamy_and_sndk(gate):
    """Contracted fail and value-added not pass. Balance sheet is not the cause."""
    frame = gate.load_gate_inputs()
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
    row = _row(gate.load_gate_inputs(), "CRWV")
    assert row["balance_sheet_credit_test"] == "fail"
    assert row["contracted_test"] != "fail"
    assert row["marky_verdict"] == "Fail: leverage trap"
    assert row["gate_inputs_asof"] == gate.SCREENING_ASOF
    assert gate.exclusion_reasons(row) == (gate.LEVERAGE_OR_CREDIT,)
    assert gate.gate_result(row) == "fail"


def test_mu_and_vnp_pass(gate):
    frame = gate.load_gate_inputs()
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
    row = _row(gate.load_gate_inputs(), "ORCL / CRWV bonds")
    assert row["contracted_test"] == "fail"
    assert row["value_added_test"] != "pass"
    assert row["balance_sheet_credit_test"] == "fail"
    assert gate.exclusion_reasons(row) == (gate.SPOT_TRAP, gate.LEVERAGE_OR_CREDIT)
    assert gate.gate_result(row) == "fail"


def test_cli_prints_pass_fail_for_the_five_names(gate, capsys):
    assert gate.main([]) == 0
    printed = _parse(capsys.readouterr().out)
    assert printed["MU"][0] == "pass"
    assert printed["VNP.TO"][0] == "pass"
    assert printed["SNDK / WDC"] == ("fail", gate.SPOT_TRAP)
    assert printed["UAMY"] == ("fail", gate.SPOT_TRAP)
    assert printed["CRWV"] == ("fail", gate.LEVERAGE_OR_CREDIT)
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
