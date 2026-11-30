"""Unit tests for DCA ladder sizing, HIFO ordering, and options signals (no network)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config
from datetime import datetime, timezone

import pandas as pd
import pytest

from modules.etf_orders import (
    allocate_weekly_dca,
    build_equity_buy_payload,
    lot_from_alpaca_fill,
    normalize_weights,
    propose_weekly_etf_buys,
)
from modules.options_orders import (
    OptionContractQuote,
    build_mleg_payload,
    credit_limit_price,
    propose_defined_risk_trade,
)
from modules.log_redaction import redact_secrets
from modules.options_sleeve import build_signal, classify_regime, size_spread_contracts
from modules.paper_portfolio import (
    Ledger,
    Lot,
    _evaluate_exits,
    process_week,
    run_paper_portfolio_step,
)


def test_weekly_contribution_is_fifty_k_over_thirteen():
    assert config.DCA_WEEKS == 13
    assert config.ETF_TARGET_CAPITAL_USD == 50_000.0
    assert abs(config.WEEKLY_CONTRIBUTION_USD - (50_000.0 / 13.0)) < 1e-9


def _sort_lots_least_gain_first(lots, price_by_ticker):
    """Mirror of modules.paper_portfolio._sort_lots_least_gain_first (pure)."""

    def key(lot):
        px = price_by_ticker[lot["ticker"]]
        pnl = lot["shares"] * px - lot["shares"] * lot["cost_per_share"]
        return (pnl, -lot["cost_per_share"], lot["opened_on"], lot["id"])

    return sorted(lots, key=key)


def test_hifo_sells_high_basis_before_low_basis_winner():
    """User example: week-1 QQQ @100 vs week-12 QQQ @200 → sell $200 lot first."""
    low = {
        "id": "w1",
        "ticker": "QQQ",
        "shares": 10,
        "cost_per_share": 100.0,
        "opened_on": "2026-09-21",
    }
    high = {
        "id": "w12",
        "ticker": "QQQ",
        "shares": 10,
        "cost_per_share": 200.0,
        "opened_on": "2026-12-07",
    }
    ordered = _sort_lots_least_gain_first([low, high], {"QQQ": 220.0})
    assert ordered[0] is high
    assert ordered[1] is low


def test_deepest_loss_sorts_first():
    loser = {
        "id": "a",
        "ticker": "XLK",
        "shares": 5,
        "cost_per_share": 100.0,
        "opened_on": "2026-01-01",
    }
    mild = {
        "id": "b",
        "ticker": "XLK",
        "shares": 5,
        "cost_per_share": 90.0,
        "opened_on": "2026-01-08",
    }
    ordered = _sort_lots_least_gain_first([mild, loser], {"XLK": 80.0})
    assert ordered[0] is loser


def test_options_regime_map():
    assert classify_regime(0.9, 55) == "q1_bullish_vol_seller"
    assert classify_regime(-0.8, 55) == "q2_bearish_vol_seller"
    assert classify_regime(0.0, 55) == "q3_neutral_vol"
    assert classify_regime(0.9, 20) == "q4_low_iv"
    signal = build_signal("SPY", 0.9, 55)
    assert signal.structure == "bull_put_spread"
    assert size_spread_contracts(1.0, 5.0, 2000) == 5


def _spy_chain() -> list[OptionContractQuote]:
    return [
        OptionContractQuote("SPY260417P00485000", "SPY", "2026-04-17", 485, "put", mid=3.2, delta=-0.25),
        OptionContractQuote("SPY260417P00480000", "SPY", "2026-04-17", 480, "put", mid=2.1, delta=-0.12),
        OptionContractQuote("SPY260417P00475000", "SPY", "2026-04-17", 475, "put", mid=1.4, delta=-0.08),
        OptionContractQuote("SPY260417C00520000", "SPY", "2026-04-17", 520, "call", mid=2.8, delta=0.25),
        OptionContractQuote("SPY260417C00525000", "SPY", "2026-04-17", 525, "call", mid=1.7, delta=0.15),
        OptionContractQuote("SPY260417C00530000", "SPY", "2026-04-17", 530, "call", mid=1.0, delta=0.10),
    ]


def test_options_order_builder():
    assert credit_limit_price(1.25) == -1.15
    as_of = datetime(2026, 3, 11, tzinfo=timezone.utc)
    bull = propose_defined_risk_trade(
        "SPY", 0.9, 55, 500.0, _spy_chain(), as_of=as_of, capital_budget_usd=2000
    )
    assert getattr(bull, "structure", None) == "bull_put_spread"
    assert bull.legs[0].side == "sell" and bull.legs[0].strike == 485
    assert bull.limit_price < 0
    payload = build_mleg_payload(bull)
    assert payload["order_class"] == "mleg"
    assert float(payload["limit_price"]) < 0

    skip = propose_defined_risk_trade(
        "QQQ",
        0.7,
        22,
        500.0,
        [OptionContractQuote(c.symbol.replace("SPY", "QQQ"), "QQQ", c.expiration_date, c.strike_price, c.type, mid=c.mid, delta=c.delta) for c in _spy_chain()],
        as_of=as_of,
    )
    assert skip.structure == "skip_low_iv"


def test_etf_dca_allocation_from_fraction_weights():
    buys = allocate_weekly_dca({"SPY": 0.6, "QQQ": 0.4}, weekly_contribution=1000.0)
    assert len(buys) == 2
    assert buys[0].ticker == "SPY" and abs(buys[0].notional - 600.0) < 1e-9
    assert buys[1].ticker == "QQQ" and abs(buys[1].notional - 400.0) < 1e-9
    payload = build_equity_buy_payload("SPY", 600.0)
    assert payload.to_dict()["side"] == "buy"
    assert payload.to_dict()["notional"] == "600.00"
    assert payload.to_dict()["type"] == "market"


def test_etf_dca_accepts_percent_weights_and_voo():
    norm = normalize_weights({"XLK": 40.0, "XLF": 60.0})
    assert abs(norm["XLK"] - 0.4) < 1e-9
    proposal = propose_weekly_etf_buys({"XLK": 40.0, "XLF": 60.0}, weekly_contribution=100.0, include_voo=True)
    assert proposal["voo_buy"]["ticker"] == "VOO"
    assert abs(proposal["deployed_notional"] - 100.0) < 1e-9
    lot = lot_from_alpaca_fill(
        ticker="XLK",
        shares=1.5,
        price=200.0,
        filled_at="2026-11-12T15:30:00Z",
        order_id="ord-1",
    )
    assert lot["ticker"] == "XLK"
    assert lot["shares"] == 1.5
    assert lot["cost_per_share"] == 200.0
    assert lot["opened_on"] == "2026-11-12"
    assert lot["source"] == "alpaca_fill"
    assert lot["status"] == "open"


def _factor_lot(ticker: str, shares: float, cost: float, opened: str, lot_id: str) -> Lot:
    day = pd.Timestamp(opened)
    return Lot(
        id=lot_id,
        strategy="factor",
        ticker=ticker,
        shares=shares,
        cost_per_share=cost,
        opened_on=day,
        run_date=day,
    )


def _opens_on(day: str, prices: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame({ticker: [px] for ticker, px in prices.items()}, index=pd.to_datetime([day]))


def test_overweight_allocated_name_trims_least_gain_lot_partially():
    """Still-allocated QQQ above target sells only the excess, high basis first."""
    as_of = pd.Timestamp("2026-11-24")
    low = _factor_lot("QQQ", 10.0, 50.0, "2026-01-05", "low-basis")
    high = _factor_lot("QQQ", 10.0, 90.0, "2026-06-01", "high-basis")
    low_opened = low.opened_on
    high_opened = high.opened_on
    ledger = Ledger(lots=[low, high])
    _evaluate_exits(
        ledger,
        as_of,
        {"QQQ": 0.75, "XLK": 0.25},
        _opens_on("2026-11-24", {"QQQ": 100.0, "XLK": 50.0}),
    )

    assert high.status == "open"
    assert high.shares == pytest.approx(5.0)
    assert high.cost_per_share == 90.0
    assert high.opened_on == high_opened
    assert high.realized_pnl is None
    assert low.status == "open"
    assert low.shares == pytest.approx(10.0)
    assert low.cost_per_share == 50.0
    assert low.opened_on == low_opened

    sells = [trade for trade in ledger.trades if trade["side"] == "sell"]
    assert len(sells) == 1
    assert sells[0]["partial"] is True
    assert sells[0]["reason"] == "hifo_trim_overweight"
    assert sells[0]["lot_id"] == "high-basis"
    assert sells[0]["shares"] == pytest.approx(5.0)
    assert sells[0]["cost_per_share"] == 90.0
    # 5 shares * ($100 - $90). The low-basis winner is not realized.
    assert ledger.cum_realized_gains == pytest.approx(50.0)
    assert ledger.cum_realized_losses == 0.0

    buys = [trade for trade in ledger.trades if trade["side"] == "buy"]
    assert len(buys) == 1
    assert buys[0]["ticker"] == "XLK"
    assert buys[0]["reason"] == "rebalance_to_target"
    assert buys[0]["amount"] == pytest.approx(500.0)
    assert ledger.cash_factor == pytest.approx(0.0)


def test_overweight_trim_respects_min_hold_and_wash_sale():
    as_of = pd.Timestamp("2026-11-24")
    young = _factor_lot("QQQ", 100.0, 80.0, "2026-11-01", "young")
    ledger = Ledger(lots=[young])
    _evaluate_exits(
        ledger,
        as_of,
        {"QQQ": 0.4, "XLK": 0.6},
        _opens_on("2026-11-24", {"QQQ": 100.0, "XLK": 50.0}),
    )
    assert young.shares == pytest.approx(100.0)
    assert young.status == "open"
    assert ledger.trades == []

    held = _factor_lot("QQQ", 100.0, 80.0, "2026-01-05", "held")
    blocked = Ledger(lots=[held], wash={"XLK": as_of})
    _evaluate_exits(
        blocked,
        as_of,
        {"QQQ": 0.4, "XLK": 0.6},
        _opens_on("2026-11-24", {"QQQ": 100.0, "XLK": 50.0}),
    )
    assert held.status == "open"
    assert held.shares == pytest.approx(40.0)
    assert held.cost_per_share == 80.0
    assert held.opened_on == pd.Timestamp("2026-01-05")
    assert blocked.cum_realized_gains == pytest.approx(60.0 * 20.0)
    assert not any(lot.ticker == "XLK" for lot in blocked.lots)
    assert blocked.cash_factor == pytest.approx(6000.0)


def test_unallocated_name_still_closes_the_whole_lot(monkeypatch):
    def _no_partial(*_args, **_kwargs):
        raise AssertionError("a zero-weight exit must call _record_sale, not a partial trim")

    monkeypatch.setattr("modules.paper_portfolio._record_partial_sale", _no_partial)
    as_of = pd.Timestamp("2026-11-24")
    opens = _opens_on("2026-11-24", {"QQQ": 80.0})

    loss = _factor_lot("QQQ", 10.0, 100.0, "2026-01-05", "loss")
    loss_book = Ledger(lots=[loss])
    _evaluate_exits(loss_book, as_of, {"XLK": 1.0}, opens)
    assert loss.status == "closed"
    assert loss.shares == pytest.approx(10.0)
    assert loss.close_reason == "tlh_exit_no_allocation"
    assert loss.realized_pnl == pytest.approx(-200.0)
    assert loss_book.trades[0]["side"] == "sell"
    assert loss_book.trades[0].get("partial") is not True

    ltcg = _factor_lot("QQQ", 4.0, 50.0, "2024-06-01", "ltcg")
    ltcg_book = Ledger(lots=[ltcg])
    _evaluate_exits(ltcg_book, as_of, {"XLK": 1.0}, _opens_on("2026-11-24", {"QQQ": 100.0}))
    assert ltcg.status == "closed"
    assert ltcg.shares == pytest.approx(4.0)
    assert ltcg.close_reason == "ltcg_exit_no_allocation"
    assert ltcg.realized_pnl == pytest.approx(200.0)
    assert ltcg_book.trades[0].get("partial") is not True


def test_process_week_trims_overweight_lot_and_keeps_basis(monkeypatch):
    opens = pd.DataFrame(
        {
            "QQQ": [100.0, 100.0],
            "XLK": [50.0, 50.0],
            "VOO": [400.0, 400.0],
        },
        index=pd.to_datetime(["2026-11-23", "2026-11-24"]),
    )

    def fake_fetch(tickers, start, end):
        cols = [ticker for ticker in tickers if ticker in opens.columns]
        return opens[cols].copy() if cols else opens.iloc[:, 0:0].copy()

    monkeypatch.setattr("modules.paper_portfolio._fetch_daily_opens", fake_fetch)
    lot = _factor_lot("QQQ", 100.0, 80.0, "2026-01-05", "qqq-old")
    opened = lot.opened_on
    ledger = Ledger(lots=[lot])
    ledger, _summary = process_week(
        "2026-11-23",
        {"QQQ": 0.4, "XLK": 0.6},
        ledger,
        run_count=20,
    )
    assert lot.status == "open"
    assert lot.shares == pytest.approx(40.0)
    assert lot.cost_per_share == 80.0
    assert lot.opened_on == opened
    assert lot.realized_pnl is None
    sells = [trade for trade in ledger.trades if trade["side"] == "sell"]
    assert len(sells) == 1
    assert sells[0]["partial"] is True
    assert sells[0]["lot_id"] == "qqq-old"
    assert sells[0]["shares"] == pytest.approx(60.0)
    assert ledger.cum_realized_gains == pytest.approx(1200.0)


def test_process_week_before_inception_is_noop(monkeypatch, capsys):
    def boom(*_args, **_kwargs):
        raise AssertionError("should not price or trade before inception")

    monkeypatch.setattr("modules.paper_portfolio._fetch_daily_opens", boom)
    lot = _factor_lot("QQQ", 10.0, 100.0, "2026-01-05", "kept")
    trades = [{"side": "buy", "ticker": "QQQ"}]
    wash = {"XLK": pd.Timestamp("2026-08-01")}
    ledger = Ledger(
        lots=[lot],
        wash=wash,
        cum_realized_gains=4.0,
        cum_realized_losses=5.0,
        cash_factor=6.0,
        cash_voo=7.0,
        trades=trades,
    )
    run_date = (pd.Timestamp(config.STRATEGY_INCEPTION_DATE) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    out, summary = process_week(run_date, {"QQQ": 1.0}, ledger, run_count=4)
    assert out is ledger
    assert summary["skipped"] is True
    assert summary["reason"] == "before_inception"
    assert summary["run_date"] == run_date
    assert summary["strategy_inception_date"] == config.STRATEGY_INCEPTION_DATE
    assert ledger.lots == [lot]
    assert lot.shares == 10.0
    assert lot.status == "open"
    assert ledger.trades is trades
    assert ledger.wash is wash
    assert ledger.cash_factor == 6.0
    assert ledger.cash_voo == 7.0
    assert ledger.cum_realized_gains == 4.0
    assert ledger.cum_realized_losses == 5.0
    assert "before strategy inception" in capsys.readouterr().out


def test_inception_date_itself_is_not_skipped(monkeypatch, capsys):
    seen = []

    def fake_fetch(tickers, start, end):
        seen.append(list(tickers))
        return pd.DataFrame(
            {ticker: [100.0] for ticker in tickers},
            index=pd.to_datetime([config.STRATEGY_INCEPTION_DATE]),
        )

    monkeypatch.setattr("modules.paper_portfolio._fetch_daily_opens", fake_fetch)
    _ledger, summary = process_week(config.STRATEGY_INCEPTION_DATE, {"QQQ": 1.0}, Ledger())
    assert seen
    assert summary.get("skipped") is not True
    assert "before strategy inception" not in capsys.readouterr().out


def test_run_paper_portfolio_step_before_inception_does_not_trade(monkeypatch, capsys):
    def boom(*_args, **_kwargs):
        raise AssertionError("before inception must not fetch, propose, save, or export")

    monkeypatch.setattr("modules.paper_portfolio._fetch_daily_opens", boom)
    monkeypatch.setattr("modules.paper_portfolio.export_paper_summary_to_supabase", boom)
    monkeypatch.setattr("modules.paper_ledger_store.save_ledger_to_supabase", boom)
    monkeypatch.setattr("modules.etf_orders.propose_tlh_sells", boom)
    monkeypatch.setattr("modules.etf_orders.maybe_place_paper_sells", boom)

    lot = _factor_lot("QQQ", 3.0, 100.0, "2026-01-05", "kept")
    ledger = Ledger(lots=[lot], cash_factor=1.5, trades=[{"side": "buy"}])
    run_date = (pd.Timestamp(config.STRATEGY_INCEPTION_DATE) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    summary = run_paper_portfolio_step(
        pd.DataFrame({"Ticker": ["QQQ"], "Target_Weight": [1.0]}),
        run_date=run_date,
        ledger=ledger,
        persist=True,
        propose_sells=True,
    )
    assert summary["skipped"] is True
    assert summary["reason"] == "before_inception"
    assert ledger.lots == [lot]
    assert lot.shares == 3.0
    assert ledger.cash_factor == 1.5
    assert ledger.trades == [{"side": "buy"}]
    note = capsys.readouterr().out.strip().splitlines()
    assert note == [f"paper portfolio skipped: {run_date} is before strategy inception {config.STRATEGY_INCEPTION_DATE}"]


def test_apca_alias_secrets_are_redacted(monkeypatch):
    for name in (
        "ALPACA_API_KEY_ID",
        "ALPACA_API_SECRET_KEY",
        "ALPACA_API_KEY",
        "ALPACA_SECRET_KEY",
        "ALPACA_API_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("APCA_API_KEY_ID", "apca-key-id-value-0001")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "apca-secret-value-0002")
    monkeypatch.setenv("APCA_API_BASE_URL", "https://paper-api.example.test/v2")
    raw = "apca-key-id-value-0001 apca-secret-value-0002 https://paper-api.example.test/v2"
    safe = redact_secrets(raw)
    assert "apca-key-id-value-0001" not in safe
    assert "apca-secret-value-0002" not in safe
    assert "paper-api.example.test" not in safe
    assert safe.count("[redacted]") >= 3


if __name__ == "__main__":
    test_weekly_contribution_is_fifty_k_over_thirteen()
    test_hifo_sells_high_basis_before_low_basis_winner()
    test_deepest_loss_sorts_first()
    test_options_regime_map()
    test_options_order_builder()
    test_etf_dca_allocation_from_fraction_weights()
    test_etf_dca_accepts_percent_weights_and_voo()
    print("ok")
