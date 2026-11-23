"""
Pure ETF DCA order construction for Alpaca paper equity buys.

Maps target weights → weekly notional buys for the $50k / 13-week ladder.
Builders stay free of network I/O — keep aligned with quirk_macro_web_dev/src/lib/etf-orders.ts.
When run_date is set, buy payloads use kind ``etf`` and sell payloads use kind ``tlh``.
"""

from __future__ import annotations

import re
import urllib.parse
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Optional
from uuid import uuid4

import config

WEEKLY_CONTRIBUTION = float(getattr(config, "WEEKLY_CONTRIBUTION_USD", 50_000.0 / 13.0))
ETF_TARGET_CAPITAL = float(getattr(config, "ETF_TARGET_CAPITAL_USD", 50_000.0))
DCA_WEEKS = int(getattr(config, "DCA_WEEKS", 13))
WEIGHT_EPS = 1e-4
# Alpaca fractional notional buys typically require >= $1.
MIN_NOTIONAL_USD = 1.0
# Alpaca client_order_id max length. Keep aligned with alpaca_client.CLIENT_ORDER_ID_MAX.
CLIENT_ORDER_ID_MAX = 48

# Alpaca's duplicate client_order_id wording, e.g. HTTP 422
# {"message":"client_order_id must be unique"}. A validation error that only
# names the field does not match. This repo's client prefixes "Alpaca HTTP {code}:".
_DUPLICATE_CLIENT_ORDER_ID_RE = re.compile(
    r"client_order_id.*(already|exists|unique|duplicate)|duplicate\s+client_order_id",
    re.IGNORECASE,
)
_ALPACA_HTTP_STATUS_RE = re.compile(r"Alpaca(?:\s+HTTP)?\s+(\d{3})\b", re.IGNORECASE)

# Statuses where an existing order still is this week's order: working,
# accepted, or already filled. Canceled, expired, rejected, and replaced
# are not — that client_order_id cannot be reused and the order did not happen.
# Same set as quirk_macro_web_dev/src/lib/etf-orders.ts isLiveOrResolvedStatus.
_LIVE_OR_RESOLVED_STATUSES = frozenset(
    {
        "new",
        "accepted",
        "pending_new",
        "partially_filled",
        "filled",
        "done_for_day",
        "held",
    }
)


@dataclass(frozen=True)
class EtfBuyAllocation:
    ticker: str
    weight: float  # fraction 0–1
    notional: float
    reason: str = "weekly_dca"


@dataclass(frozen=True)
class EquityBuyPayload:
    symbol: str
    notional: str
    side: str = "buy"
    type: str = "market"
    time_in_force: str = "day"
    client_order_id: Optional[str] = None

    def to_dict(self) -> dict[str, str]:
        payload = {
            "symbol": self.symbol,
            "notional": self.notional,
            "side": self.side,
            "type": self.type,
            "time_in_force": self.time_in_force,
        }
        if self.client_order_id:
            payload["client_order_id"] = self.client_order_id
        return payload


def normalize_weights(weights: Mapping[str, float]) -> dict[str, float]:
    """Accept fraction (sum≈1) or percent (sum≈100) maps; drop non-positive / tiny weights."""
    cleaned: dict[str, float] = {}
    for raw_ticker, raw_w in weights.items():
        ticker = str(raw_ticker).strip().upper()
        try:
            w = float(raw_w)
        except (TypeError, ValueError):
            continue
        if not ticker or w <= WEIGHT_EPS:
            continue
        cleaned[ticker] = w
    if not cleaned:
        return {}
    total = sum(cleaned.values())
    if total <= 0:
        return {}
    # Heuristic: portfolio weights stored as percent sum near 100.
    scale = 100.0 if total > 1.5 else 1.0
    out = {t: (w / scale) for t, w in cleaned.items() if (w / scale) > WEIGHT_EPS}
    renorm = sum(out.values())
    if renorm <= 0:
        return {}
    return {t: w / renorm for t, w in out.items()}


def allocate_weekly_dca(
    weights: Mapping[str, float],
    *,
    weekly_contribution: float = WEEKLY_CONTRIBUTION,
    min_notional: float = MIN_NOTIONAL_USD,
    reason: str = "weekly_dca",
) -> list[EtfBuyAllocation]:
    """
    Split weekly_contribution across normalized target weights.
    Skips legs below min_notional (remainder stays undeployed for this step).
    """
    if weekly_contribution <= 0:
        return []
    norm = normalize_weights(weights)
    buys: list[EtfBuyAllocation] = []
    for ticker, weight in sorted(norm.items(), key=lambda kv: (-kv[1], kv[0])):
        notional = round(weekly_contribution * weight, 2)
        if notional < min_notional:
            continue
        buys.append(
            EtfBuyAllocation(
                ticker=ticker,
                weight=weight,
                notional=notional,
                reason=reason,
            )
        )
    return buys


def build_client_order_id(kind: str, strategy: str, run_date: str, symbol: str) -> str:
    """Deterministic Alpaca client_order_id, truncated to 48 characters.

    Format is ``{kind}-{strategy}-{run_date}-{symbol}``. Buys use kind ``etf``
    and sells use kind ``tlh``.
    """
    return f"{kind}-{strategy}-{run_date}-{symbol}"[:CLIENT_ORDER_ID_MAX]


def _run_date_stamp(run_date: Optional[str]) -> Optional[str]:
    """Calendar day used in a client_order_id. Blank means omit the id."""
    if run_date is None:
        return None
    text = str(run_date).strip()
    if not text:
        return None
    # A timestamp still names the same day, so the rerun id stays stable.
    if len(text) >= 10 and text[4] == "-" and text[7] == "-":
        return text[:10]
    return text


def _stamped_client_order_id(
    kind: str,
    strategy: str,
    run_date: Optional[str],
    symbol: str,
) -> Optional[str]:
    stamp = _run_date_stamp(run_date)
    if stamp is None:
        return None
    strategy_s = str(strategy or "factor").strip().lower() or "factor"
    return build_client_order_id(kind, strategy_s, stamp, symbol)


def build_equity_buy_payload(
    ticker: str,
    notional: float,
    *,
    run_date: Optional[str] = None,
    strategy: str = "factor",
) -> EquityBuyPayload:
    if notional < MIN_NOTIONAL_USD:
        raise ValueError(f"notional must be >= {MIN_NOTIONAL_USD}")
    symbol = ticker.strip().upper()
    if not symbol:
        raise ValueError("ticker required")
    return EquityBuyPayload(
        symbol=symbol,
        notional=f"{float(notional):.2f}",
        client_order_id=_stamped_client_order_id("etf", strategy, run_date, symbol),
    )


def propose_weekly_etf_buys(
    weights: Mapping[str, float],
    *,
    weekly_contribution: float = WEEKLY_CONTRIBUTION,
    include_voo: bool = False,
    run_date: Optional[str] = None,
) -> dict[str, Any]:
    """Pure proposal: factor sleeve (+ optional parallel VOO sleeve)."""
    factor = allocate_weekly_dca(weights, weekly_contribution=weekly_contribution)
    factor_payloads = [
        {
            "ticker": b.ticker,
            "weight": b.weight,
            "notional": b.notional,
            "reason": b.reason,
            "order": build_equity_buy_payload(
                b.ticker, b.notional, run_date=run_date, strategy="factor"
            ).to_dict(),
        }
        for b in factor
    ]
    voo: Optional[dict[str, Any]] = None
    if include_voo and weekly_contribution >= MIN_NOTIONAL_USD:
        voo = {
            "ticker": "VOO",
            "weight": 1.0,
            "notional": round(weekly_contribution, 2),
            "reason": "weekly_voo_dca",
            "order": build_equity_buy_payload(
                "VOO", weekly_contribution, run_date=run_date, strategy="voo"
            ).to_dict(),
        }
    deployed = sum(b["notional"] for b in factor_payloads)
    return {
        "weekly_contribution": weekly_contribution,
        "etf_target_capital": ETF_TARGET_CAPITAL,
        "dca_weeks": DCA_WEEKS,
        "buys": factor_payloads,
        "voo_buy": voo,
        "deployed_notional": round(deployed, 2),
        "undeployed_notional": round(max(0.0, weekly_contribution - deployed), 2),
    }


def lot_from_alpaca_fill(
    *,
    ticker: str,
    shares: float,
    price: float,
    filled_at: Optional[str] = None,
    order_id: Optional[str] = None,
    strategy: str = "factor",
    reason: str = "weekly_dca",
    run_date: Optional[str] = None,
) -> dict[str, Any]:
    """
    Map an Alpaca equity fill into our paper tax-lot shape.
    HIFO/TLH sell path continues to operate on these lots; this only opens buys.
    """
    if shares <= 0 or price <= 0:
        raise ValueError("shares and price must be positive")
    opened = (filled_at or datetime.now(timezone.utc).isoformat()).replace("Z", "+00:00")
    # Prefer calendar date for lot opened_on.
    try:
        opened_on = datetime.fromisoformat(opened).date().isoformat()
    except ValueError:
        opened_on = opened[:10]
    return {
        "id": order_id or str(uuid4()),
        "strategy": strategy,
        "ticker": ticker.strip().upper(),
        "shares": float(shares),
        "cost_per_share": float(price),
        "opened_on": opened_on,
        "run_date": run_date or opened_on,
        "status": "open",
        "source": "alpaca_fill",
        "order_id": order_id,
        "reason": reason,
    }


@dataclass(frozen=True)
class EquitySellPayload:
    symbol: str
    qty: str
    side: str = "sell"
    type: str = "market"
    time_in_force: str = "day"
    client_order_id: Optional[str] = None

    def to_dict(self) -> dict[str, str]:
        payload = {
            "symbol": self.symbol,
            "qty": self.qty,
            "side": self.side,
            "type": self.type,
            "time_in_force": self.time_in_force,
        }
        if self.client_order_id:
            payload["client_order_id"] = self.client_order_id
        return payload


def build_equity_sell_payload(
    ticker: str,
    qty: float,
    *,
    run_date: Optional[str] = None,
    strategy: str = "factor",
) -> EquitySellPayload:
    q = float(qty)
    if q <= 0:
        raise ValueError("qty must be positive")
    symbol = ticker.strip().upper()
    if not symbol:
        raise ValueError("ticker required")
    # Alpaca accepts fractional qty strings.
    qty_str = f"{q:.6f}".rstrip("0").rstrip(".")
    return EquitySellPayload(
        symbol=symbol,
        qty=qty_str,
        client_order_id=_stamped_client_order_id("tlh", strategy, run_date, symbol),
    )


def propose_tlh_sells(trades: list[Mapping[str, Any]]) -> dict[str, Any]:
    """
    Build paper equity sell proposals from ledger trade tape (this week only).

    Design: propose-and-confirm by default. Auto-place only when
    config.PAPER_AUTO_PLACE_SELLS is True and confirm=True is passed downstream.
    """
    sells: list[dict[str, Any]] = []
    for trade in trades or []:
        if str(trade.get("side") or "").lower() != "sell":
            continue
        if str(trade.get("strategy") or "factor").lower() == "voo":
            # VOO sleeve is buy-and-hold; ignore accidental sells.
            continue
        ticker = str(trade.get("ticker") or "").upper()
        try:
            shares = float(trade.get("shares") or 0.0)
        except (TypeError, ValueError):
            continue
        if not ticker or shares <= 0:
            continue
        payload = build_equity_sell_payload(
            ticker,
            shares,
            run_date=None if trade.get("date") is None else str(trade.get("date")),
            strategy=str(trade.get("strategy") or "factor"),
        )
        sells.append(
            {
                "ticker": ticker,
                "shares": shares,
                "price": trade.get("price"),
                "reason": trade.get("reason"),
                "lot_id": trade.get("lot_id"),
                "date": trade.get("date"),
                "order": payload.to_dict(),
            }
        )
    return {
        "mode": "propose_and_confirm",
        "auto_place_config": bool(getattr(config, "PAPER_AUTO_PLACE_SELLS", False)),
        "sells": sells,
        "count": len(sells),
        "notes": (
            "Desk checklist: review wash-sale peers, confirm paper-api base URL, "
            "then place with confirm=True only on paper."
        ),
    }


def _is_duplicate_client_order_id_error(error: str) -> bool:
    """True when Alpaca rejected the place because this client_order_id is taken.

    When the message names an HTTP status, only 422 counts. A 400 that merely
    mentions the field is a validation error, not a duplicate order.
    """
    text = str(error)
    if _DUPLICATE_CLIENT_ORDER_ID_RE.search(text) is None:
        return False
    http = _ALPACA_HTTP_STATUS_RE.search(text)
    return http is None or http.group(1) == "422"


def _fetch_order_by_client_order_id(client_order_id: str) -> Optional[dict[str, Any]]:
    from modules.alpaca_client import alpaca_get

    quoted = urllib.parse.quote(client_order_id, safe="")
    data = alpaca_get(f"/orders:by_client_order_id?client_order_id={quoted}")
    if not isinstance(data, dict):
        return None
    return data


def _duplicate_sell_recovery(
    order: Mapping[str, Any],
    exc: BaseException,
    ticker: Any,
) -> tuple[str, Any]:
    """Classify a failed sell place.

    A duplicate client_order_id is success only after GET
    /orders:by_client_order_id shows an order that is still live or filled.
    Canceled, expired, rejected, replaced, and unknown statuses stay errors.
    """
    if not _is_duplicate_client_order_id_error(str(exc)):
        return "error", f"{ticker}: {exc}"
    client_order_id = str(order.get("client_order_id") or "").strip()
    if not client_order_id:
        return "error", f"{ticker}: {exc}"
    try:
        existing = _fetch_order_by_client_order_id(client_order_id)
    except Exception as lookup_exc:  # noqa: BLE001
        return "error", f"{ticker}: {exc} (lookup failed: {lookup_exc})"
    if not existing:
        return "error", f"{ticker}: {exc}"
    status = str(existing.get("status") or "").strip().lower()
    if status in _LIVE_OR_RESOLVED_STATUSES:
        return "placed", existing
    shown = status or "unknown"
    return (
        "error",
        f"{ticker}: order {client_order_id} already exists with status {shown}; sell was not placed",
    )


def maybe_place_paper_sells(
    sell_proposal: Mapping[str, Any],
    *,
    confirm: bool = True,
) -> dict[str, Any]:
    """
    Place proposed equity sells on Alpaca paper only when PAPER_AUTO_PLACE_SELLS is True.
    Otherwise return the proposal unchanged (HITL).

    A rerun that hits Alpaca's duplicate client_order_id error is treated as
    success only when GET /orders:by_client_order_id shows the existing order
    is still live or filled. Canceled, expired, rejected, and replaced orders
    stay failures.
    """
    auto = bool(getattr(config, "PAPER_AUTO_PLACE_SELLS", False))
    sells = list(sell_proposal.get("sells") or [])
    if not auto:
        return {
            "auto_place": False,
            "placed": [],
            "skipped": len(sells),
            "reason": "PAPER_AUTO_PLACE_SELLS is False — propose only",
        }
    from modules.alpaca_client import place_equity_order

    placed: list[dict[str, Any]] = []
    errors: list[str] = []
    for item in sells:
        order = dict(item.get("order") or {})
        ticker = item.get("ticker")
        try:
            resp = place_equity_order(order, confirm=confirm)
            placed.append({"ticker": ticker, "response": resp})
        except Exception as exc:  # noqa: BLE001
            kind, payload = _duplicate_sell_recovery(order, exc, ticker)
            if kind == "placed":
                placed.append({"ticker": ticker, "response": payload, "idempotent": True})
            else:
                errors.append(str(payload))
    return {
        "auto_place": True,
        "placed": placed,
        "errors": errors,
        "skipped": 0,
    }
