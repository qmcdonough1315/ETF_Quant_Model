"""option_iv_history schema preflight (no live Supabase)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]

# Dec 1, 2026 IV refresh: PostgREST PGRST204 before dividend_yield migration.
_PGRST204_DIVIDEND_YIELD = (
    "{'message': \"Could not find the 'dividend_yield' column of "
    "'option_iv_history' in the schema cache\", 'code': 'PGRST204', "
    "'hint': None, 'details': None}"
)


def _load_check_supabase():
    path = ROOT / "scripts" / "check_supabase.py"
    spec = importlib.util.spec_from_file_location("check_supabase_schema_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_upsert_iv():
    path = ROOT / "scripts" / "upsert_iv_history_csv.py"
    spec = importlib.util.spec_from_file_location("upsert_iv_history_schema_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _SchemaQuery:
    def __init__(self, table: str, client: "_SchemaClient"):
        self.table = table
        self.client = client
        self._select = None
        self._limit = None

    def select(self, columns, **kwargs):
        self._select = columns
        return self

    def limit(self, n):
        self._limit = n
        return self

    def execute(self):
        self.client.ops.append(
            ("execute", self.table, self._select, self._limit),
        )
        if self.client.raise_on_execute is not None:
            raise self.client.raise_on_execute
        return self.client.response


class _SchemaClient:
    def __init__(self, *, response=None, raise_on_execute=None):
        self.response = response
        self.raise_on_execute = raise_on_execute
        self.ops: list = []

    def table(self, name):
        return _SchemaQuery(name, self)


def test_run_schema_ok_when_columns_exist(capsys):
    mod = _load_check_supabase()
    client = _SchemaClient(response=type("R", (), {"data": [{"ticker": "SPY"}]})())
    assert mod.run_schema(client) == 0
    out = capsys.readouterr().out.strip()
    assert out == "schema ok"
    assert client.ops[0][2] == mod.OPTION_IV_SCHEMA_COLUMNS


def test_run_schema_fails_on_pgrst204_dividend_yield(capsys):
    mod = _load_check_supabase()
    client = _SchemaClient(raise_on_execute=RuntimeError(_PGRST204_DIVIDEND_YIELD))
    assert mod.run_schema(client) == 1
    out = capsys.readouterr().out
    assert "schema cache" not in out
    assert "PGRST204" not in out
    assert mod._SCHEMA_FIX_MESSAGE.strip() in out


def test_main_schema_flag_uses_run_schema(monkeypatch, capsys):
    mod = _load_check_supabase()
    client = _SchemaClient(response=type("R", (), {"data": []})())
    monkeypatch.setenv("SUPABASE_URL", "https://proj.supabase.co")
    monkeypatch.setenv("SUPABASE_KEY", "service-role-secret")
    monkeypatch.setattr(mod, "_client_from_env", lambda: client)
    code = mod.main(["--schema"])
    assert code == 0
    assert capsys.readouterr().out.strip() == "schema ok"


def test_upsert_exits_before_read_when_schema_missing(monkeypatch, tmp_path, capsys):
    upsert_mod = _load_upsert_iv()
    chk = _load_check_supabase()
    client = _SchemaClient(raise_on_execute=RuntimeError(_PGRST204_DIVIDEND_YIELD))

    monkeypatch.setattr(upsert_mod, "_check_supabase_module", lambda: chk)
    monkeypatch.setattr(chk, "_require_supabase_env", lambda: None)
    monkeypatch.setattr(chk, "_client_from_env", lambda: client)

    csv_path = tmp_path / "rows.csv"
    csv_path.write_text("ticker,as_of_date,atm_iv\nSPY,2026-01-01,0.2\n")

    def fail_read(_):
        raise AssertionError("read_csv should not run when schema preflight fails")

    monkeypatch.setattr(pd, "read_csv", fail_read)
    monkeypatch.setattr(
        sys,
        "argv",
        ["upsert_iv_history_csv.py", str(csv_path)],
    )
    with pytest.raises(SystemExit) as exc:
        upsert_mod.main()
    assert exc.value.code == 1
    assert chk._SCHEMA_FIX_MESSAGE.strip() in capsys.readouterr().out


def test_workflows_run_schema_before_iv_append():
    iv = (ROOT / ".github" / "workflows" / "iv_refresh.yml").read_text()
    weekly = (ROOT / ".github" / "workflows" / "weekly_run.yml").read_text()
    assert "check_supabase.py --schema" in iv
    assert iv.rfind("check_supabase.py --schema") < iv.rfind(
        "refresh_option_iv_history.py"
    )
    assert "check_supabase.py --schema" in weekly
    schema_step = weekly.index("- name: Check option_iv_history schema")
    theta_step = weekly.index("- name: Refresh option IV history")
    assert schema_step < theta_step
    schema_block = weekly[schema_step:theta_step]
    assert "continue-on-error: true" in schema_block