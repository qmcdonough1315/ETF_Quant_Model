"""client_order_id idempotency for Alpaca equity orders.

alpaca_post and alpaca_get are mocked. These tests do not use the network.
"""

from __future__ import annotations

import urllib.request

import pytest

import config
from modules.alpaca_client import place_equity_order
from modules.etf_orders import (
    CLIENT_ORDER_ID_MAX,
    build_client_order_id,
    build_equity_buy_payload,
    build_equity_sell_payload,
    maybe_place_paper_sells,
    propose_tlh_sells,
    propose_weekly_etf_buys,
)

DUPLICATE_422 = (
    'Alpaca HTTP 422: {"code":42210000,"message":"client_order_id must be unique"}'
)
CLIENT_ID = "tlh-factor-2026-11-23-XLK"


@pytest.fixture(autouse=True)
def _block_network(monkeypatch):
    def _no(*_args, **_kwargs):
        raise AssertionError("network call attempted")

    monkeypatch.setattr(urllib.request, "urlopen", _no)


def test_auto_place_flag_stays_off():
    assert config.PAPER_AUTO_PLACE_SELLS is False


def test_build_client_order_id_format_and_truncation():
    assert (
        build_client_order_id("etf", "factor", "2026-11-23", "SPY")
        == "etf-factor-2026-11-23-SPY"
    )
    assert (
        build_client_order_id("tlh", "factor", "2026-11-23", "XLK")
        == "tlh-factor-2026-11-23-XLK"
    )
    symbol = "X" * 40
    raw = f"etf-factor-2026-11-23-{symbol}"
    got = build_client_order_id("etf", "factor", "2026-11-23", symbol)
    assert len(raw) > CLIENT_ORDER_ID_MAX
    assert got == raw[:CLIENT_ORDER_ID_MAX]
    assert len(got) == 48


def test_payloads_stamp_client_order_id_only_when_run_date_given():
    bare_buy = build_equity_buy_payload("spy", 600.0).to_dict()
    assert "client_order_id" not in bare_buy
    assert bare_buy["side"] == "buy"
    assert bare_buy["notional"] == "600.00"

    buy = build_equity_buy_payload(
        "spy",
        600.0,
        run_date="2026-11-19T15:00:00Z",
        strategy="Factor",
    ).to_dict()
    assert buy["symbol"] == "SPY"
    assert buy["client_order_id"] == "etf-factor-2026-11-19-SPY"
    assert len(buy["client_order_id"]) <= 48

    bare_sell = build_equity_sell_payload("xlk", 3.5).to_dict()
    assert "client_order_id" not in bare_sell
    sell = build_equity_sell_payload(
        "xlk", 3.5, run_date="2026-10-01", strategy="factor"
    ).to_dict()
    assert sell["side"] == "sell"
    assert sell["qty"] == "3.5"
    assert sell["client_order_id"] == "tlh-factor-2026-10-01-XLK"

    huge = build_equity_sell_payload("x" * 80, 1.0, run_date="2026-11-23").to_dict()
    assert len(huge["client_order_id"]) == 48
    assert huge["client_order_id"] == build_client_order_id(
        "tlh", "factor", "2026-11-23", "X" * 80
    )


def test_proposals_carry_kind_specific_ids():
    buys = propose_weekly_etf_buys(
        {"XLK": 0.5, "XLF": 0.5},
        weekly_contribution=100.0,
        include_voo=True,
        run_date="2026-11-23",
    )
    assert buys["buys"][0]["order"]["client_order_id"].startswith("etf-factor-2026-11-23-")
    assert buys["voo_buy"]["order"]["client_order_id"] == "etf-voo-2026-11-23-VOO"
    plain = propose_weekly_etf_buys({"XLK": 1.0}, weekly_contribution=100.0)
    assert "client_order_id" not in plain["buys"][0]["order"]

    proposal = propose_tlh_sells(
        [
            {
                "side": "sell",
                "ticker": "XLK",
                "shares": 3.5,
                "strategy": "factor",
                "date": "2026-10-01",
            },
            {"side": "sell", "ticker": "VOO", "shares": 1.0, "strategy": "voo", "date": "2026-10-01"},
        ]
    )
    assert proposal["count"] == 1
    assert proposal["sells"][0]["order"]["client_order_id"] == "tlh-factor-2026-10-01-XLK"


def test_place_equity_order_forwards_and_bounds_client_order_id(monkeypatch):
    captured: dict = {}

    def fake_post(path, body):
        captured["path"] = path
        captured["body"] = body
        return {"id": "ord-1", "status": "accepted"}

    monkeypatch.setattr("modules.alpaca_client.alpaca_post", fake_post)
    resp = place_equity_order(
        {
            "symbol": "xlk",
            "side": "sell",
            "qty": "3.5",
            "client_order_id": f"  {CLIENT_ID}  ",
        },
        confirm=True,
    )
    assert resp["id"] == "ord-1"
    assert captured["path"] == "/orders"
    assert captured["body"]["client_order_id"] == CLIENT_ID
    assert captured["body"]["symbol"] == "XLK"
    assert captured["body"]["side"] == "sell"
    assert captured["body"]["qty"] == "3.5"
    assert "notional" not in captured["body"]

    place_equity_order(
        {"symbol": "SPY", "side": "buy", "notional": "10.00", "client_order_id": "   "},
        confirm=True,
    )
    assert "client_order_id" not in captured["body"]

    exact = "y" * 48
    place_equity_order(
        {"symbol": "SPY", "side": "buy", "notional": "10", "client_order_id": exact},
        confirm=True,
    )
    assert captured["body"]["client_order_id"] == exact

    def boom(_path, _body):
        raise AssertionError("alpaca_post should not run for an over-long id")

    monkeypatch.setattr("modules.alpaca_client.alpaca_post", boom)
    with pytest.raises(RuntimeError, match="at most 48"):
        place_equity_order(
            {
                "symbol": "SPY",
                "side": "buy",
                "notional": "10",
                "client_order_id": "x" * 49,
            },
            confirm=True,
        )


def _sell_proposal(client_order_id: str = CLIENT_ID) -> dict:
    return {
        "sells": [
            {
                "ticker": "XLK",
                "order": {
                    "symbol": "XLK",
                    "qty": "3.5",
                    "side": "sell",
                    "type": "market",
                    "time_in_force": "day",
                    "client_order_id": client_order_id,
                },
            }
        ]
    }


def _patch_broker(monkeypatch, post, get=None):
    gets: list[str] = []

    def fake_get(path):
        gets.append(path)
        if get is None:
            raise AssertionError(f"unexpected GET {path}")
        return get(path)

    monkeypatch.setattr(config, "PAPER_AUTO_PLACE_SELLS", True)
    monkeypatch.setattr("modules.alpaca_client.alpaca_post", post)
    monkeypatch.setattr("modules.alpaca_client.alpaca_get", fake_get)
    return gets


def test_successful_place_does_not_look_up_client_order_id(monkeypatch):
    posted = {}

    def post(path, body):
        posted["path"] = path
        posted["body"] = body
        return {"id": "ord-new", "status": "accepted", "client_order_id": body["client_order_id"]}

    gets = _patch_broker(monkeypatch, post)
    result = maybe_place_paper_sells(_sell_proposal())
    assert gets == []
    assert posted["path"] == "/orders"
    assert posted["body"]["client_order_id"] == CLIENT_ID
    assert result["errors"] == []
    assert result["placed"][0]["response"]["id"] == "ord-new"
    assert "idempotent" not in result["placed"][0]


@pytest.mark.parametrize(
    "status",
    ["new", "accepted", "pending_new", "partially_filled", "filled", "done_for_day", "held"],
)
def test_duplicate_client_order_id_succeeds_when_existing_order_is_live(monkeypatch, status):
    def post(_path, _body):
        raise RuntimeError(DUPLICATE_422)

    def get(path):
        assert path.startswith("/orders:by_client_order_id?client_order_id=")
        assert CLIENT_ID in path
        return {"id": "ord-existing", "status": status, "client_order_id": CLIENT_ID}

    gets = _patch_broker(monkeypatch, post, get)
    result = maybe_place_paper_sells(_sell_proposal())
    assert len(gets) == 1
    assert result["errors"] == []
    assert result["skipped"] == 0
    placed = result["placed"][0]
    assert placed["idempotent"] is True
    assert placed["ticker"] == "XLK"
    assert placed["response"]["id"] == "ord-existing"
    assert placed["response"]["status"] == status


@pytest.mark.parametrize(
    "status",
    ["canceled", "Canceled", "expired", "rejected", "replaced", "pending_cancel", "suspended", ""],
)
def test_duplicate_client_order_id_is_not_success_when_order_is_dead(monkeypatch, status):
    def post(_path, _body):
        raise RuntimeError(DUPLICATE_422)

    def get(_path):
        return {"id": "ord-dead", "status": status, "client_order_id": CLIENT_ID}

    _patch_broker(monkeypatch, post, get)
    result = maybe_place_paper_sells(_sell_proposal())
    assert result["placed"] == []
    assert len(result["errors"]) == 1
    assert "sell was not placed" in result["errors"][0]
    assert CLIENT_ID in result["errors"][0]
    shown = status.strip().lower() or "unknown"
    assert shown in result["errors"][0]


@pytest.mark.parametrize(
    "message",
    [
        "Alpaca HTTP 400: client_order_id must be unique",
        "Alpaca HTTP 422: client_order_id length must be <= 48",
        "Alpaca HTTP 403: insufficient buying power",
        "client_order_id is invalid",
        "duplicate order",
    ],
)
def test_non_duplicate_errors_do_not_look_up_the_order(monkeypatch, message):
    def post(_path, _body):
        raise RuntimeError(message)

    gets = _patch_broker(monkeypatch, post)
    result = maybe_place_paper_sells(_sell_proposal())
    assert gets == []
    assert result["placed"] == []
    assert message in result["errors"][0]


def test_duplicate_without_http_prefix_still_looks_up(monkeypatch):
    def post(_path, _body):
        raise RuntimeError("client_order_id already exists")

    def get(_path):
        return {"id": "ord-existing", "status": "new"}

    gets = _patch_broker(monkeypatch, post, get)
    result = maybe_place_paper_sells(_sell_proposal())
    assert len(gets) == 1
    assert result["errors"] == []
    assert result["placed"][0]["idempotent"] is True


def test_duplicate_lookup_failure_is_not_success(monkeypatch):
    def post(_path, _body):
        raise RuntimeError(DUPLICATE_422)

    def get(_path):
        raise RuntimeError("Alpaca HTTP 404: order not found")

    _patch_broker(monkeypatch, post, get)
    result = maybe_place_paper_sells(_sell_proposal())
    assert result["placed"] == []
    assert "lookup failed" in result["errors"][0]
    assert "404" in result["errors"][0]


def test_duplicate_without_client_order_id_is_not_success(monkeypatch):
    def post(_path, _body):
        raise RuntimeError(DUPLICATE_422)

    gets = _patch_broker(monkeypatch, post)
    proposal = _sell_proposal()
    del proposal["sells"][0]["order"]["client_order_id"]
    result = maybe_place_paper_sells(proposal)
    assert gets == []
    assert result["placed"] == []
    assert "must be unique" in result["errors"][0]


def test_flag_off_does_not_post(monkeypatch):
    def boom(*_args, **_kwargs):
        raise AssertionError("broker called while auto-place is off")

    monkeypatch.setattr("modules.alpaca_client.alpaca_post", boom)
    monkeypatch.setattr("modules.alpaca_client.alpaca_get", boom)
    result = maybe_place_paper_sells(_sell_proposal())
    assert result["auto_place"] is False
    assert result["placed"] == []
    assert result["skipped"] == 1
    assert config.PAPER_AUTO_PLACE_SELLS is False
