"""Failed Supabase writes must fail the process. No live Supabase or market data."""

from __future__ import annotations

import importlib.util
import sys
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from modules.databento_iv_bootstrap import run_bootstrap as databento_run_bootstrap
from modules.log_redaction import redact_secrets
from modules.supabase_exporter import export_to_supabase
from modules.thetadata_iv_bootstrap import (
    AtmIvRow,
    OptionIvUpsertError,
    run_bootstrap as theta_run_bootstrap,
)

ROOT = Path(__file__).resolve().parents[1]


def _load_script(filename: str, mod_name: str):
    path = ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _atm(ticker: str = "SPY", day: date = date(2026, 11, 20)) -> AtmIvRow:
    return AtmIvRow(
        as_of_date=day,
        ticker=ticker,
        atm_iv=0.2,
        dte=30,
        call_iv=0.2,
        put_iv=0.2,
        spot=500.0,
        call_strike=500.0,
        put_strike=500.0,
        call_mid=1.0,
        put_mid=1.0,
    )


class _FakeTheta:
    def __init__(self, **_kwargs):
        pass

    def bootstrap_symbol(self, ticker, start, end):
        return [_atm(ticker, end)]


def _patch_theta(monkeypatch):
    monkeypatch.setenv("THETADATA_API_KEY", "theta-test-key")
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.setattr(
        "modules.thetadata_iv_bootstrap.ThetaIvBootstrapper",
        _FakeTheta,
    )


def _portfolio():
    return pd.DataFrame(
        {
            "Ticker": ["SPY"],
            "Target_Weight": [1.0],
            "Total_Expected_Return_3M": [0.02],
            "Volatility": [0.04],
        }
    )


def _forecast():
    return {"predictions": {"Mkt_RF": 0.01}}


class _InsertResult:
    def __init__(self, data):
        self.data = data


class _InsertTable:
    def __init__(self, execute):
        self._execute = execute
        self.records = None

    def insert(self, records):
        self.records = records
        return self

    def execute(self):
        return self._execute(self.records)


class _InsertClient:
    def __init__(self, execute):
        self.table_name = None
        self._table = _InsertTable(execute)

    def table(self, name):
        self.table_name = name
        return self._table


def test_redact_secrets_strips_keys_and_credential_urls(monkeypatch):
    monkeypatch.setenv("SUPABASE_KEY", "service-role-secret")
    monkeypatch.setenv("SUPABASE_URL", "https://proj.supabase.co")
    raw = (
        "POST https://proj.supabase.co/rest/v1/factor_predictions"
        "?apikey=service-role-secret failed"
    )
    safe = redact_secrets(raw)
    assert "service-role-secret" not in safe
    assert "supabase.co" not in safe
    assert "apikey=" not in safe
    assert redact_secrets("price feed down") == "price feed down"


def test_redact_secrets_covers_apca_aliases_without_alpaca_names(monkeypatch):
    for name in (
        "ALPACA_API_KEY_ID",
        "ALPACA_API_SECRET_KEY",
        "ALPACA_API_KEY",
        "ALPACA_SECRET_KEY",
        "ALPACA_API_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("APCA_API_SECRET_KEY", "apca-only-secret-value")
    safe = redact_secrets("broker rejected apca-only-secret-value")
    assert "apca-only-secret-value" not in safe
    assert "[redacted]" in safe


def test_thetadata_upsert_failure_writes_csv_then_raises(monkeypatch, tmp_path, capsys):
    _patch_theta(monkeypatch)
    monkeypatch.setenv("SUPABASE_KEY", "service-role-secret")
    artifact = tmp_path / "atm.csv"

    def fake_upsert(df):
        assert artifact.exists()
        assert "SPY" in artifact.read_text()
        raise RuntimeError(
            "upsert https://proj.supabase.co/rest?apikey=service-role-secret"
        )

    monkeypatch.setattr("modules.thetadata_iv_bootstrap.upsert_supabase", fake_upsert)
    with pytest.raises(OptionIvUpsertError, match="option_iv_history upsert failed") as exc:
        theta_run_bootstrap(
            ["SPY"],
            start=date(2026, 11, 20),
            end=date(2026, 11, 20),
            artifact_path=artifact,
            upsert=True,
        )
    assert exc.value.__cause__ is None
    assert "service-role-secret" not in str(exc.value)
    out = capsys.readouterr().out
    assert "Supabase upsert skipped/failed" in out
    assert "service-role-secret" not in out
    assert "supabase.co" not in out
    assert "apikey=" not in out


def test_thetadata_skips_upsert_when_not_requested(monkeypatch, tmp_path):
    _patch_theta(monkeypatch)
    called = {"n": 0}

    def fake_upsert(df):
        called["n"] += 1
        raise AssertionError("upsert was not requested")

    monkeypatch.setattr("modules.thetadata_iv_bootstrap.upsert_supabase", fake_upsert)
    artifact = tmp_path / "atm.csv"
    frame = theta_run_bootstrap(
        ["SPY"],
        start=date(2026, 11, 20),
        end=date(2026, 11, 20),
        artifact_path=artifact,
        upsert=False,
    )
    assert called["n"] == 0
    assert len(frame) == 1
    assert artifact.exists()


def test_databento_upsert_failure_writes_csv_then_raises(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("DATABENTO_API_KEY", raising=False)
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.setenv("SUPABASE_KEY", "service-role-secret")
    day = date(2024, 1, 5)
    artifact = tmp_path / "databento.csv"
    spots = {"SPY": {day: 100.0}}

    def fake_upsert(df):
        assert artifact.exists()
        text = artifact.read_text()
        assert "SPY" in text
        raise RuntimeError(
            "upsert https://proj.supabase.co/rest?apikey=service-role-secret"
        )

    monkeypatch.setattr("modules.thetadata_iv_bootstrap.upsert_supabase", fake_upsert)
    with patch(
        "modules.databento_iv_bootstrap.spot_from_yfinance",
        side_effect=lambda ticker, *args, **kwargs: spots[ticker],
    ), patch(
        "modules.databento_iv_bootstrap.get_cost_usd",
        return_value=0.1,
    ), patch(
        "modules.databento_iv_bootstrap._atm_row_for_day",
        side_effect=lambda ticker, day, spot, api_key=None, **_kwargs: _atm(ticker, day),
    ):
        with pytest.raises(OptionIvUpsertError, match="option_iv_history upsert failed"):
            databento_run_bootstrap(
                ["SPY"],
                start=day,
                end=day,
                budget_usd=10.0,
                artifact_path=artifact,
                upsert=True,
                backwards=True,
            )
    out = capsys.readouterr().out
    assert "[databento-iv] Supabase upsert skipped/failed" in out
    assert "service-role-secret" not in out
    assert "supabase.co" not in out


def test_refresh_exits_1_and_annotates_when_upsert_fails(monkeypatch, tmp_path, capsys):
    _patch_theta(monkeypatch)
    monkeypatch.setenv("SUPABASE_KEY", "service-role-secret")
    monkeypatch.chdir(tmp_path)

    def fake_upsert(df):
        raise RuntimeError("upsert apikey=service-role-secret")

    monkeypatch.setattr("modules.thetadata_iv_bootstrap.upsert_supabase", fake_upsert)
    script = _load_script("refresh_option_iv_history.py", "refresh_option_iv_history_under_test")
    monkeypatch.setattr(
        sys,
        "argv",
        ["refresh_option_iv_history.py", "--days", "1"],
    )
    code = script.main()
    captured = capsys.readouterr()
    combined = captured.out + captured.err
    assert code == 1
    assert "::error::option_iv_history upsert failed" in combined
    assert "service-role-secret" not in combined
    csv_path = tmp_path / "data" / "option_iv_history" / "atm_iv_refresh.csv"
    assert csv_path.exists()
    assert "SPY" in csv_path.read_text()


def test_refresh_other_failures_exit_1_without_upsert_annotation(monkeypatch, capsys):
    script = _load_script("refresh_option_iv_history.py", "refresh_option_iv_history_other")

    def fake_run(*_args, **_kwargs):
        raise RuntimeError("ThetaData down")

    monkeypatch.setattr(script, "run_bootstrap", fake_run)
    monkeypatch.setattr(sys, "argv", ["refresh_option_iv_history.py", "--days", "1"])
    assert script.main() == 1
    captured = capsys.readouterr()
    assert "ThetaData down" in captured.err
    assert "::error::option_iv_history upsert failed" not in captured.out + captured.err


def test_export_reraises_redacted_error(monkeypatch, capsys):
    monkeypatch.setenv("SUPABASE_URL", "https://proj.supabase.co")
    monkeypatch.setenv("SUPABASE_KEY", "service-role-secret")
    client = _InsertClient(
        lambda _records: (_ for _ in ()).throw(
            RuntimeError(
                "POST https://proj.supabase.co/rest/v1/factor_predictions"
                "?apikey=service-role-secret"
            )
        )
    )
    monkeypatch.setattr("modules.supabase_exporter.create_client", lambda url, key: client)
    with pytest.raises(RuntimeError, match="Failed to export to Supabase") as exc:
        export_to_supabase(_forecast(), _portfolio())
    assert client.table_name == "factor_predictions"
    assert exc.value.__cause__ is None
    assert "service-role-secret" not in str(exc.value)
    out = capsys.readouterr().out
    assert "Failed to export to Supabase" in out
    assert "service-role-secret" not in out
    assert "supabase.co" not in out
    assert "https://" not in out


def test_export_missing_credentials_raises(monkeypatch, capsys):
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_KEY", raising=False)
    with pytest.raises(RuntimeError, match="Supabase credentials not found"):
        export_to_supabase(_forecast(), _portfolio())
    assert "Supabase credentials not found. Skipping export." in capsys.readouterr().out


def test_export_success_still_returns(monkeypatch, capsys):
    monkeypatch.setenv("SUPABASE_URL", "https://proj.supabase.co")
    monkeypatch.setenv("SUPABASE_KEY", "service-role-secret")
    client = _InsertClient(lambda records: _InsertResult([{"id": 1}]))
    monkeypatch.setattr("modules.supabase_exporter.create_client", lambda url, key: client)
    export_to_supabase(_forecast(), _portfolio())
    assert client._table.records
    out = capsys.readouterr().out
    assert "Successfully exported" in out
    assert "service-role-secret" not in out


def _patch_main(monkeypatch, tmp_path, *, export, paper):
    from datetime import datetime

    from tests.test_live_data_freshness import _macro_panel

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "main.live_decision_asof",
        lambda today=None: pd.Period("2026-11", freq="M"),
    )

    class _FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 11, 23)

    monkeypatch.setattr("main.datetime", _FixedDatetime)
    monkeypatch.setattr("main._load_wash_restricted_tickers", lambda: [])
    monkeypatch.setattr("main.run_kalman_filter_regressions", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        "main.generate_factor_forecasts",
        lambda *args, **kwargs: {"predictions": {"Mkt_RF": 0.01}},
    )
    picks = _portfolio()
    betas = pd.DataFrame({"Ticker": ["SPY"], "Mkt_RF": [1.0]})
    monkeypatch.setattr(
        "main.score_and_rank_funds",
        lambda **kwargs: (picks, betas, picks),
    )
    monkeypatch.setattr("main.composites_from_scores_df", lambda frame: {})
    monkeypatch.setattr(
        "main.portfolio_expected_metrics",
        lambda *args, **kwargs: (0.02, 0.04, 0.5),
    )
    monkeypatch.setattr(
        "main.run_realism_diagnostics",
        lambda **kwargs: {"severity": "ok", "flags": [], "meta": {}},
    )
    monkeypatch.setattr("main.format_realism_report", lambda report: "ok")
    monkeypatch.setattr("main.realism_metric_records", lambda report, execution_date: [])
    idx = pd.period_range(end="2026-10", periods=4, freq="M")
    factors = pd.DataFrame({"Mkt_RF": [0.01] * len(idx)}, index=idx)
    factors.attrs["source"] = "live"
    factors.attrs["latest_month"] = idx.max()
    macro = _macro_panel("2026-10", daily_end="2026-11", source="live")
    monkeypatch.setattr(
        "main.fetch_all_data",
        lambda *args, **kwargs: (pd.DataFrame(), factors, macro),
    )
    monkeypatch.setattr("main.export_to_supabase", export)
    monkeypatch.setattr("main.run_paper_portfolio_step", paper)


def test_main_paper_failure_still_exports_then_exits_1(monkeypatch, tmp_path, capsys):
    from main import main

    monkeypatch.setenv("SUPABASE_KEY", "service-role-secret")
    order: list[str] = []

    def export(**kwargs):
        order.append("export")

    def paper(*args, **kwargs):
        order.append("paper")
        raise RuntimeError("price feed https://proj.supabase.co?apikey=service-role-secret")

    _patch_main(monkeypatch, tmp_path, export=export, paper=paper)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    assert order == ["export", "paper"]
    out = capsys.readouterr().out
    assert "Paper portfolio step failed" in out
    assert "service-role-secret" not in out
    assert "supabase.co" not in out


def test_main_export_failure_exits_1_after_the_attempt(monkeypatch, tmp_path, capsys):
    from main import main

    order: list[str] = []

    def export(**kwargs):
        order.append("export")
        raise RuntimeError("Failed to export to Supabase: insert rejected")

    def paper(*args, **kwargs):
        order.append("paper")
        return {
            "strategy_value": 1.0,
            "voo_value": 1.0,
            "net_taxable": 0.0,
            "run_count": 1,
        }

    _patch_main(monkeypatch, tmp_path, export=export, paper=paper)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    assert order == ["export", "paper"]
    assert "Factor export failed" in capsys.readouterr().out


def test_main_real_exporter_missing_credentials_exits_1(monkeypatch, tmp_path, capsys):
    from main import main

    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_KEY", raising=False)
    order: list[str] = []

    def paper(*args, **kwargs):
        order.append("paper")
        return {
            "strategy_value": 1.0,
            "voo_value": 1.0,
            "net_taxable": 0.0,
            "run_count": 1,
        }

    _patch_main(
        monkeypatch,
        tmp_path,
        export=export_to_supabase,
        paper=paper,
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    assert order == ["paper"]
    out = capsys.readouterr().out
    assert "Supabase credentials not found. Skipping export." in out
    assert "Factor export failed" in out


class _Response:
    def __init__(self, data, count):
        self.data = data
        self.count = count


class _Query:
    def __init__(self, table: str, client: "_ReadClient"):
        self.table = table
        self.client = client

    def select(self, *args, **kwargs):
        self.client.ops.append((self.table, "select"))
        return self

    def eq(self, *args, **kwargs):
        self.client.ops.append((self.table, "eq", args))
        return self

    def order(self, *args, **kwargs):
        return self

    def limit(self, *args, **kwargs):
        return self

    def insert(self, *args, **kwargs):
        raise AssertionError("freshness check issued an insert")

    def upsert(self, *args, **kwargs):
        raise AssertionError("freshness check issued an upsert")

    def update(self, *args, **kwargs):
        raise AssertionError("freshness check issued an update")

    def delete(self, *args, **kwargs):
        raise AssertionError("freshness check issued a delete")

    def execute(self):
        self.client.ops.append((self.table, "execute"))
        return self.client.responses.pop(0)


class _ReadClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.ops: list = []

    def table(self, name):
        return _Query(name, self)


def _iv_row(day: str, secret: str = "service-role-secret"):
    return _Response([{"as_of_date": day, "note": secret}], count=4)


def _phase1_iv_responses(overrides: dict[str, str | None] | None = None) -> list:
    from modules.options_sleeve import PHASE1_OPTIONABLE_ETFS

    overrides = overrides or {}
    out: list = []
    for ticker in PHASE1_OPTIONABLE_ETFS:
        day = overrides.get(ticker, "2026-11-27")
        if day is None:
            out.append(_Response([], count=0))
        else:
            out.append(_iv_row(day))
    return out


def _freshness():
    return _load_script("check_supabase.py", "check_supabase_under_test")


def test_weekday_gap_bounds():
    mod = _freshness()
    friday = date(2026, 11, 27)
    assert mod.weekday_gap(friday, friday) == 0
    assert mod.weekday_gap(date(2026, 11, 20), friday) == 5
    assert mod.weekday_gap(date(2026, 11, 19), friday) == 6
    assert mod.weekday_gap(friday, date(2026, 11, 28)) == 0
    assert mod.weekday_gap(friday, date(2026, 11, 30)) == 1


def test_freshness_fails_when_iv_or_factors_are_stale(capsys):
    mod = _freshness()
    settled = date(2026, 11, 27)
    client = _ReadClient(
        _phase1_iv_responses(
            {
                "SPY": "2026-11-27",
                "QQQ": "2026-11-20",
                "IWM": "2026-11-19",
            }
        )
        + [_Response([], count=0)]
    )
    code = mod.run_freshness(
        client,
        run_date=date(2026, 11, 30),
        settled=settled,
    )
    out = capsys.readouterr().out
    assert code == 1
    assert "ticker=SPY rows=4 max_as_of_date=2026-11-27" in out
    assert "ticker=QQQ rows=4 max_as_of_date=2026-11-20" in out
    assert "weekday_gap=5" in out
    assert "ticker=IWM rows=4 max_as_of_date=2026-11-19" in out
    assert "weekday_gap=6" in out
    assert "::error::option_iv_history freshness check failed for IWM" in out
    assert "factor_predictions execution_date=2026-11-30 rows=0" in out
    assert "::error::factor_predictions has no row for execution_date 2026-11-30" in out
    assert "service-role-secret" not in out
    assert all(op[1] != "insert" for op in client.ops)
    from modules.options_sleeve import PHASE1_OPTIONABLE_ETFS

    assert [op[0] for op in client.ops if op[1] == "execute"] == [
        "option_iv_history",
    ] * len(PHASE1_OPTIONABLE_ETFS) + ["factor_predictions"]


def test_freshness_fails_when_a_ticker_has_no_rows(capsys):
    mod = _freshness()
    client = _ReadClient(_phase1_iv_responses({"QQQ": None}))
    code = mod.run_freshness(
        client,
        check_factors=False,
        run_date=date(2026, 11, 30),
        settled=date(2026, 11, 27),
    )
    out = capsys.readouterr().out
    assert code == 1
    assert "ticker=QQQ rows=0 max_as_of_date=none" in out
    assert "weekday_gap=none" in out
    assert "::error::option_iv_history freshness check failed for QQQ" in out
    assert "service-role-secret" not in out


def test_freshness_warns_on_stale_sector_iv_without_failing_job(capsys):
    mod = _freshness()
    settled = date(2026, 11, 27)
    client = _ReadClient(
        _phase1_iv_responses({"XLK": "2026-11-10"})
        + [_Response([{"execution_date": "2026-11-30"}], count=12)]
    )
    code = mod.run_freshness(
        client,
        run_date=date(2026, 11, 30),
        settled=settled,
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "ticker=XLK" in out
    assert "::warning::option_iv_history freshness check stale for XLK" in out
    assert "::error::option_iv_history freshness check failed" not in out


def test_freshness_passes_when_dates_are_current(capsys):
    mod = _freshness()
    client = _ReadClient(
        _phase1_iv_responses({"SPY": "2026-11-25", "QQQ": "2026-11-25", "IWM": "2026-11-25"})
        + [_Response([{"execution_date": "2026-11-30"}], count=12)]
    )
    code = mod.run_freshness(
        client,
        run_date=date(2026, 11, 30),
        settled=date(2026, 11, 27),
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "rows=12" in out
    assert "::error::" not in out
    assert "service-role-secret" not in out


def test_freshness_iv_only_does_not_read_factors(monkeypatch, capsys):
    mod = _freshness()
    monkeypatch.setenv("SUPABASE_URL", "https://proj.supabase.co")
    monkeypatch.setenv("SUPABASE_KEY", "service-role-secret")
    client = _ReadClient(_phase1_iv_responses())
    monkeypatch.setattr(mod, "_client_from_env", lambda: client)
    monkeypatch.setattr(mod, "current_run_date", lambda: date(2026, 11, 30))
    monkeypatch.setattr(
        "modules.thetadata_iv_bootstrap.last_settled_eod_date",
        lambda: date(2026, 11, 27),
    )
    code = mod.main(["--freshness", "--checks", "iv"])
    out = capsys.readouterr().out
    assert code == 0
    assert "factor_predictions" not in out
    assert "service-role-secret" not in out
    assert "supabase.co" not in out
    from modules.options_sleeve import PHASE1_OPTIONABLE_ETFS

    tables = [op[0] for op in client.ops if op[1] == "execute"]
    assert tables == ["option_iv_history"] * len(PHASE1_OPTIONABLE_ETFS)


def test_freshness_read_error_is_redacted(monkeypatch, capsys):
    mod = _freshness()

    class Boom:
        def table(self, name):
            return self

        def select(self, *args, **kwargs):
            return self

        def eq(self, *args, **kwargs):
            return self

        def order(self, *args, **kwargs):
            return self

        def limit(self, *args, **kwargs):
            return self

        def execute(self):
            raise RuntimeError(
                "GET https://proj.supabase.co/rest/v1/option_iv_history"
                "?apikey=service-role-secret"
            )

    monkeypatch.setenv("SUPABASE_URL", "https://proj.supabase.co")
    monkeypatch.setenv("SUPABASE_KEY", "service-role-secret")
    code = mod.run_freshness(
        Boom(),
        check_factors=False,
        run_date=date(2026, 11, 30),
        settled=date(2026, 11, 27),
    )
    out = capsys.readouterr().out
    assert code == 1
    assert "Supabase read failed" in out
    assert "service-role-secret" not in out
    assert "supabase.co" not in out


def test_workflows_fail_closed_and_keep_thetadata_soft_skip():
    iv = (ROOT / ".github" / "workflows" / "iv_refresh.yml").read_text()
    weekly = (ROOT / ".github" / "workflows" / "weekly_run.yml").read_text()
    assert "THETADATA_API_KEY not set" in iv
    assert "exit 0" in iv
    assert "check_supabase.py --freshness --checks iv" in iv
    assert iv.rfind("check_supabase.py --freshness --checks iv") > iv.rfind(
        "refresh_option_iv_history.py"
    )
    assert "continue-on-error: true" in weekly
    assert "python main.py" in weekly
    assert "check_supabase.py --freshness" in weekly
    assert "--checks iv" not in weekly
    assert weekly.rfind("check_supabase.py --freshness") > weekly.rfind("python main.py")


def test_weekly_run_uploads_realism_and_backtest_summaries():
    weekly = (ROOT / ".github" / "workflows" / "weekly_run.yml").read_text()
    start = weekly.index("- name: Upload realism and backtest summaries")
    block = weekly[start:]
    assert start > weekly.rfind("python main.py")
    assert "if: always()" in block
    assert "uses: actions/upload-artifact@v7" in block
    assert "retention-days: 30" in block
    assert "data/realism/" in block
    assert "artifacts/**/summary.json" in block
    assert "data/option_iv_history" not in block
    assert ".env" not in block
