"""
Bootstrap daily ~30 DTE ATM IV from ThetaData free-tier EOD option reports.

IV definition (v1): average of call and put Black–Scholes IVs from mid prices
for strikes nearest spot, targeting ~30 calendar DTE.

The rate defaults to 0 and the dividend yield defaults to 0, so a call that
does not opt in prices the same IVs as before. Pass ``dividend_yield`` and a
``rate_by_date`` map (from :func:`fetch_dtb3_rate_by_date`) to use a continuous
dividend and the 3-month T-bill as of the quote date.

:func:`run_bootstrap` opts in when ``FRED_API_KEY`` is set: it loads DTB3 from
ten days before the window through the end date and prices each session with
that print (no look-ahead) and the ticker's trailing twelve-month dividend
yield. When the key is missing it warns and keeps r=0 and q=0.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable, Iterable, Mapping, Optional
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import pandas as pd

from modules.black_scholes_iv import implied_volatility, mid_price, rate_on_or_before
from modules.dividend_yield import resolve_dividend_yield, trailing_dividend_yield
from modules.log_redaction import redact_secrets
from modules.options_sleeve import PHASE1_OPTIONABLE_ETFS


TARGET_DTE = 30
MAX_DTE = 45
MIN_DTE = 20
STRIKE_RANGE = 3  # strikes above/below spot + ATM
REQUEST_PAUSE_SEC = 3.2  # stay under free-tier ~20 req/min
DEFAULT_RATE = 0.0
# Stored on each row so a later read can tell a zero-rate IV from a DTB3 one.
IV_PRICING_R0Q0 = "r0q0"
IV_PRICING_DTB3_TTM = "dtb3_ttm"
R0_WARNING = (
    "[iv-pricing] WARNING: FRED_API_KEY is not set; "
    "ATM IVs are still priced at r=0 and q=0."
)
# 3-Month Treasury Bill, secondary market, discount basis, percent.
DTB3_SERIES_ID = "DTB3"
FRED_OBSERVATIONS_URL = "https://api.stlouisfed.org/fred/series/observations"
ET = ZoneInfo("America/New_York")


def last_settled_eod_date(as_of: Optional[datetime] = None) -> date:
    """
    Free-tier EOD is delayed ~1 day and rejects current-day pulls with expiration='*'.
    Use ET calendar and stay at least 2 calendar days behind 'now' for safety.
    """
    now = as_of or datetime.now(ET)
    if now.tzinfo is None:
        now = now.replace(tzinfo=ET)
    else:
        now = now.astimezone(ET)
    return (now - timedelta(days=2)).date()



@dataclass(frozen=True)
class AtmIvRow:
    as_of_date: date
    ticker: str
    atm_iv: float
    dte: int
    call_iv: Optional[float]
    put_iv: Optional[float]
    spot: float
    call_strike: Optional[float]
    put_strike: Optional[float]
    call_mid: Optional[float]
    put_mid: Optional[float]
    source: str = "thetadata_eod"
    rate: float = 0.0
    dividend_yield: float = 0.0
    iv_pricing: str = IV_PRICING_R0Q0


def _as_date(value) -> Optional[date]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        return None
    return ts.date()


def _right_norm(value) -> Optional[str]:
    if value is None:
        return None
    s = str(value).strip().upper()
    if s in {"C", "CALL"}:
        return "call"
    if s in {"P", "PUT"}:
        return "put"
    return None


def _fred_api_key(api_key: Optional[str]) -> str:
    if api_key is None:
        api_key = os.environ.get("FRED_API_KEY", "")
    return str(api_key).strip()


def _redact_secret(text: str, secret: str) -> str:
    if secret:
        return str(text).replace(secret, "REDACTED")
    return str(text)


def _fred_http_get(url: str) -> bytes:
    """Default GET. Not used when the caller passes ``http_get`` (tests)."""
    from urllib.request import Request, urlopen

    req = Request(
        url,
        headers={
            "User-Agent": (
                "QuirkMacroETFQuant/1.0 "
                "(+https://github.com/qmcdonough1315/ETF_Quant_Model)"
            )
        },
    )
    with urlopen(req, timeout=30) as resp:
        return resp.read()


def fetch_dtb3_rate_by_date(
    start: date,
    end: date,
    *,
    api_key: Optional[str] = None,
    http_get: Optional[Callable[[str], bytes]] = None,
) -> dict[date, float]:
    """3-month T-bill (FRED DTB3) as a decimal rate, keyed by observation date.

    DTB3 is published in percent (5.25 means 5.25%). Values are divided by 100
    and passed through as the Black–Scholes ``rate``. Missing prints (``"."``)
    are dropped. Observations outside ``[start, end]`` are dropped.

    The key is ``api_key`` or the ``FRED_API_KEY`` environment variable. It is
    not written to disk and is stripped from error text. ``http_get`` receives
    the request URL and returns the body; tests pass a fake so this function
    does not open a socket. The default getter runs only when this function
    is called without one.

    Look up a quote with :func:`modules.black_scholes_iv.rate_on_or_before` so
    a later print is never used. One FRED page (limit 100000) covers the full
    daily history of this series.
    """
    key = _fred_api_key(api_key)
    if not key:
        raise RuntimeError("FRED_API_KEY is not set")
    getter = http_get or _fred_http_get
    query = urlencode(
        {
            "series_id": DTB3_SERIES_ID,
            "api_key": key,
            "file_type": "json",
            "observation_start": start.isoformat(),
            "observation_end": end.isoformat(),
            "sort_order": "asc",
            "limit": 100000,
            "offset": 0,
        }
    )
    url = f"{FRED_OBSERVATIONS_URL}?{query}"
    try:
        raw = getter(url)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"DTB3 request failed: {_redact_secret(exc, key)}") from None
    if isinstance(raw, str):
        body = raw
    else:
        body = raw.decode("utf-8")
    try:
        payload = json.loads(body)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"DTB3 response was not JSON ({exc})") from None
    if payload.get("error_message"):
        message = _redact_secret(payload["error_message"], key)
        raise RuntimeError(f"DTB3: {message}")
    observations = payload.get("observations") or []
    count = int(payload.get("count") or len(observations))
    if count > len(observations):
        raise RuntimeError(
            f"DTB3 returned {len(observations)} of {count} observations; narrow the window"
        )
    out: dict[date, float] = {}
    for obs in observations:
        obs_date = _as_date(obs.get("date"))
        if obs_date is None or obs_date < start or obs_date > end:
            continue
        text = str(obs.get("value", "")).strip()
        if text in {"", "."}:
            continue
        try:
            percent = float(text)
        except (TypeError, ValueError):
            continue
        if percent != percent or percent == float("inf") or percent == float("-inf"):
            continue
        out[obs_date] = percent / 100.0
    return out


def pick_atm_iv_for_day(
    opt_day: pd.DataFrame,
    spot: float,
    as_of: date,
    *,
    rate: float = DEFAULT_RATE,
    dividend_yield: float = 0.0,
    rate_by_date: Optional[Mapping[date, float]] = None,
    target_dte: int = TARGET_DTE,
) -> Optional[AtmIvRow]:
    """Select ~30 DTE ATM call/put and average their IVs.

    ``dividend_yield`` defaults to 0. ``rate_by_date``, when set, replaces
    ``rate`` with the latest observation on or before ``as_of`` (no look-ahead).
    Build that map with :func:`fetch_dtb3_rate_by_date`. If every print is after
    ``as_of``, ``rate`` is kept. Omitting both arguments leaves IVs unchanged.
    """
    pricing = IV_PRICING_R0Q0
    if rate_by_date is not None:
        rate = rate_on_or_before(rate_by_date, as_of, default=rate)
        pricing = IV_PRICING_DTB3_TTM
    if opt_day is None or opt_day.empty or not (spot > 0):
        return None

    df = opt_day.copy()
    df["expiration_d"] = df["expiration"].map(_as_date)
    df["right_n"] = df["right"].map(_right_norm)
    df["strike_f"] = pd.to_numeric(df["strike"], errors="coerce")
    df = df.dropna(subset=["expiration_d", "right_n", "strike_f"])
    if df.empty:
        return None

    df["dte"] = df["expiration_d"].map(lambda d: (d - as_of).days)
    df = df[(df["dte"] >= MIN_DTE) & (df["dte"] <= MAX_DTE)]
    if df.empty:
        return None

    # Prefer expiry closest to target DTE.
    expiries = (
        df.groupby("expiration_d", as_index=False)["dte"]
        .first()
        .assign(abs_diff=lambda x: (x["dte"] - target_dte).abs())
        .sort_values(["abs_diff", "dte"])
    )
    best_exp = expiries.iloc[0]["expiration_d"]
    best_dte = int(expiries.iloc[0]["dte"])
    dated = df[df["expiration_d"] == best_exp].copy()
    dated["abs_spot"] = (dated["strike_f"] - spot).abs()

    call_iv = put_iv = None
    call_strike = put_strike = None
    call_mid = put_mid = None

    for side in ("call", "put"):
        side_df = dated[dated["right_n"] == side].sort_values(["abs_spot", "strike_f"])
        if side_df.empty:
            continue
        row = side_df.iloc[0]
        bid = float(row["bid"]) if pd.notna(row.get("bid")) else None
        ask = float(row["ask"]) if pd.notna(row.get("ask")) else None
        close = float(row["close"]) if pd.notna(row.get("close")) else None
        px = mid_price(bid, ask, close)
        if px is None:
            continue
        iv = implied_volatility(
            price=px,
            spot=spot,
            strike=float(row["strike_f"]),
            time_years=max(best_dte, 1) / 365.0,
            right=side,
            rate=rate,
            dividend_yield=dividend_yield,
        )
        if iv is None:
            continue
        if side == "call":
            call_iv, call_strike, call_mid = iv, float(row["strike_f"]), px
        else:
            put_iv, put_strike, put_mid = iv, float(row["strike_f"]), px

    ivs = [v for v in (call_iv, put_iv) if v is not None]
    if not ivs:
        return None
    return AtmIvRow(
        as_of_date=as_of,
        ticker="",  # filled by caller
        atm_iv=float(sum(ivs) / len(ivs)),
        dte=best_dte,
        call_iv=call_iv,
        put_iv=put_iv,
        spot=float(spot),
        call_strike=call_strike,
        put_strike=put_strike,
        call_mid=call_mid,
        put_mid=put_mid,
        rate=float(rate),
        dividend_yield=float(dividend_yield),
        iv_pricing=pricing,
    )


class ThetaIvBootstrapper:
    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        pause_sec: float = REQUEST_PAUSE_SEC,
        rate: float = DEFAULT_RATE,
        dividend_yield: float = 0.0,
        rate_by_date: Optional[Mapping[date, float]] = None,
        dividend_yield_for: Optional[Callable[[str, date], float]] = None,
    ):
        try:
            from thetadata import ThetaClient  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "thetadata import failed. Install deps with: "
                "pip install thetadata python-dotenv pandas numpy"
            ) from exc

        self.api_key = api_key
        self.pause_sec = pause_sec
        self.rate = rate
        self.dividend_yield = dividend_yield
        self.rate_by_date = rate_by_date
        self.dividend_yield_for = dividend_yield_for
        self._last_request = 0.0
        self.client = self._new_client()

    def _new_client(self):
        from thetadata import ThetaClient

        kwargs = {"dataframe_type": "pandas"}
        if self.api_key:
            kwargs["api_key"] = self.api_key
        return ThetaClient(**kwargs)

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request
        if elapsed < self.pause_sec:
            time.sleep(self.pause_sec - elapsed)
        self._last_request = time.monotonic()

    def _is_auth_error(self, exc: BaseException) -> bool:
        text = str(exc).lower()
        return "unauthenticated" in text or "invalid session" in text

    def _call(self, fn, *, retries: int = 3):
        """Run a ThetaData call with throttle + session-reset retries."""
        last_exc: Optional[BaseException] = None
        for attempt in range(retries):
            self._throttle()
            try:
                return fn()
            except Exception as exc:  # noqa: BLE001 - vendor client raises varied types
                last_exc = exc
                if self._is_auth_error(exc) and attempt + 1 < retries:
                    print(f"[iv-bootstrap] session reset (attempt {attempt + 1}); recreating client")
                    time.sleep(2.0 * (attempt + 1))
                    self.client = self._new_client()
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def stock_eod(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        df = self._call(
            lambda: self.client.stock_history_eod(symbol=symbol, start_date=start, end_date=end)
        )
        if df is None or len(df) == 0:
            return pd.DataFrame()
        out = df.copy()
        # Column names vary slightly; normalize.
        cols = {c.lower(): c for c in out.columns}
        date_col = cols.get("created") or cols.get("date") or cols.get("timestamp")
        close_col = cols.get("close")
        if date_col is None or close_col is None:
            return pd.DataFrame()
        out["as_of_date"] = out[date_col].map(_as_date)
        out["close"] = pd.to_numeric(out[close_col], errors="coerce")
        return out.dropna(subset=["as_of_date", "close"])[["as_of_date", "close"]]

    def option_eod_chunk(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        df = self._call(
            lambda: self.client.option_history_eod(
                symbol=symbol,
                expiration="*",
                start_date=start,
                end_date=end,
                max_dte=MAX_DTE,
                strike_range=STRIKE_RANGE,
            )
        )
        if df is None or len(df) == 0:
            return pd.DataFrame()
        return df

    def bootstrap_symbol(
        self,
        symbol: str,
        start: date,
        end: date,
        *,
        chunk_days: int = 14,
    ) -> list[AtmIvRow]:
        symbol = symbol.upper()
        spots = self.stock_eod(symbol, start, end)
        if spots.empty:
            print(f"[iv-bootstrap] {symbol}: no stock EOD in window")
            return []
        spot_map = {r.as_of_date: float(r.close) for r in spots.itertuples(index=False)}

        rows: list[AtmIvRow] = []
        cursor = start
        chunk_i = 0
        while cursor <= end:
            chunk_end = min(cursor + timedelta(days=chunk_days - 1), end)
            chunk_i += 1
            print(f"[iv-bootstrap] {symbol}: options chunk {chunk_i} {cursor}→{chunk_end}")
            opt = self.option_eod_chunk(symbol, cursor, chunk_end)
            if not opt.empty:
                # Attach trade date from `created` (EOD report date).
                opt = opt.copy()
                opt["as_of_date"] = opt["created"].map(_as_date)
                for as_of, day in opt.groupby("as_of_date"):
                    if as_of is None or as_of not in spot_map:
                        continue
                    q_source = (
                        self.dividend_yield_for
                        if self.dividend_yield_for is not None
                        else self.dividend_yield
                    )
                    q = resolve_dividend_yield(symbol, as_of, q_source)
                    picked = pick_atm_iv_for_day(
                        day,
                        spot_map[as_of],
                        as_of,
                        rate=self.rate,
                        dividend_yield=q,
                        rate_by_date=self.rate_by_date,
                    )
                    if picked is None:
                        continue
                    rows.append(stamp_atm_row(picked, symbol))
            cursor = chunk_end + timedelta(days=1)
        # Deduplicate by date (last wins).
        by_date = {r.as_of_date: r for r in rows}
        return [by_date[d] for d in sorted(by_date)]


def stamp_atm_row(
    picked: AtmIvRow,
    ticker: str,
    *,
    source: Optional[str] = None,
) -> AtmIvRow:
    """Copy a picked row onto ``ticker``, keeping the rate and dividend used."""
    return AtmIvRow(
        as_of_date=picked.as_of_date,
        ticker=ticker,
        atm_iv=picked.atm_iv,
        dte=picked.dte,
        call_iv=picked.call_iv,
        put_iv=picked.put_iv,
        spot=picked.spot,
        call_strike=picked.call_strike,
        put_strike=picked.put_strike,
        call_mid=picked.call_mid,
        put_mid=picked.put_mid,
        source=picked.source if source is None else source,
        rate=picked.rate,
        dividend_yield=picked.dividend_yield,
        iv_pricing=picked.iv_pricing,
    )


def rows_to_frame(rows: Iterable[AtmIvRow]) -> pd.DataFrame:
    records = [
        {
            "as_of_date": r.as_of_date.isoformat(),
            "ticker": r.ticker,
            "atm_iv": r.atm_iv,
            "dte": r.dte,
            "call_iv": r.call_iv,
            "put_iv": r.put_iv,
            "spot": r.spot,
            "call_strike": r.call_strike,
            "put_strike": r.put_strike,
            "call_mid": r.call_mid,
            "put_mid": r.put_mid,
            "source": r.source,
            "rate": r.rate,
            "dividend_yield": r.dividend_yield,
            "iv_pricing": r.iv_pricing,
        }
        for r in rows
    ]
    return pd.DataFrame.from_records(records)


def default_history_window(as_of: Optional[date] = None) -> tuple[date, date]:
    """Free tier: ~1y history, EOD delayed; never include the current ET session day."""
    end = as_of or last_settled_eod_date()
    # Guard against accidental current-day / same-day windows.
    settled = last_settled_eod_date()
    if end > settled:
        end = settled
    start = end - timedelta(days=365)
    # Free access table cites 2023-06-01 as first date; clamp defensively.
    floor = date(2023, 6, 1)
    if start < floor:
        start = floor
    return start, end


def write_artifact(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)
    return path


class OptionIvUpsertError(RuntimeError):
    """A requested option_iv_history upsert did not land."""


def upsert_frame_or_raise(df: pd.DataFrame, *, log_prefix: str) -> int:
    """Upsert ``df``. On failure, log a redacted line and raise.

    The local artifact is the caller's job and must already be on disk.
    The raised message is a fixed string so callers can match it without
    echoing credentials that may have been inside the client exception.
    """
    try:
        return upsert_supabase(df)
    except OptionIvUpsertError:
        raise
    except Exception as exc:
        safe = redact_secrets(exc)
        print(f"{log_prefix} Supabase upsert skipped/failed: {safe}")
        raise OptionIvUpsertError("option_iv_history upsert failed") from None


def upsert_supabase(df: pd.DataFrame) -> int:
    """Upsert into option_iv_history. Returns rows attempted."""
    import os

    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_KEY")
    if not url or not key:
        raise RuntimeError("SUPABASE_URL / SUPABASE_KEY missing — wrote local artifact only.")
    if df.empty:
        return 0
    from supabase import create_client

    client = create_client(url, key)
    payload = df.where(pd.notnull(df), None).to_dict(orient="records")
    # Chunk to keep payloads modest.
    n = 0
    for i in range(0, len(payload), 200):
        chunk = payload[i : i + 200]
        client.table("option_iv_history").upsert(
            chunk, on_conflict="as_of_date,ticker,source"
        ).execute()
        n += len(chunk)
    return n


def load_iv_pricing_inputs(
    start: date,
    end: date,
    *,
    http_get: Optional[Callable[[str], bytes]] = None,
) -> tuple[Optional[dict[date, float]], Optional[Callable[[str, date], float]]]:
    """DTB3 map and trailing-dividend callable, or ``(None, None)`` when r=0.

    The map starts ten calendar days before ``start`` so the first session
    still sees the prior print. A missing ``FRED_API_KEY`` prints
    :data:`R0_WARNING` and does not call FRED or yfinance. Callers then keep
    rate 0 and dividend yield 0, which matches the pre-DTB3 IVs.
    """
    if not _fred_api_key(None):
        print(R0_WARNING)
        return None, None
    window_start = start - timedelta(days=10)
    rates = fetch_dtb3_rate_by_date(window_start, end, http_get=http_get)
    print(
        f"[iv-pricing] using DTB3 ({len(rates)} prints, {window_start.isoformat()} "
        f"→ {end.isoformat()}) and trailing twelve-month dividend yield."
    )
    return rates, trailing_dividend_yield


def run_bootstrap(
    tickers: Iterable[str] = PHASE1_OPTIONABLE_ETFS,
    *,
    start: Optional[date] = None,
    end: Optional[date] = None,
    artifact_path: Optional[Path] = None,
    upsert: bool = True,
) -> pd.DataFrame:
    import os

    api_key = os.environ.get("THETADATA_API_KEY")
    if not api_key:
        raise RuntimeError("THETADATA_API_KEY is not set in this environment.")

    s, e = default_history_window(end)
    if start is not None:
        s = start
    if end is not None:
        e = end

    rate_by_date, dividend_for = load_iv_pricing_inputs(s, e)
    boot_kwargs: dict = {"api_key": api_key}
    if rate_by_date is not None:
        boot_kwargs["rate_by_date"] = rate_by_date
        boot_kwargs["dividend_yield_for"] = dividend_for
    boot = ThetaIvBootstrapper(**boot_kwargs)
    all_rows: list[AtmIvRow] = []
    out = artifact_path or Path("data/option_iv_history/atm_iv_bootstrap.csv")
    for ticker in tickers:
        print(f"[iv-bootstrap] {ticker} {s} → {e}", flush=True)
        try:
            symbol_rows = boot.bootstrap_symbol(ticker, s, e)
        except Exception as exc:  # noqa: BLE001
            print(f"[iv-bootstrap] {ticker} FAILED: {exc}", flush=True)
            # Persist progress so a later resume still has completed names.
            df_partial = rows_to_frame(all_rows)
            write_artifact(df_partial, out)
            raise
        all_rows.extend(symbol_rows)
        print(f"[iv-bootstrap] {ticker}: {len(symbol_rows)} days", flush=True)
        # Checkpoint after each ticker.
        write_artifact(rows_to_frame(all_rows), out)

    df = rows_to_frame(all_rows)
    write_artifact(df, out)
    print(f"[iv-bootstrap] wrote {len(df)} rows → {out}")

    if upsert:
        n = upsert_frame_or_raise(df, log_prefix="[iv-bootstrap]")
        print(f"[iv-bootstrap] upserted {n} rows to Supabase option_iv_history")
    return df
