#!/usr/bin/env python3
"""
Report-only check: equity up, credit wider.

Prints how many years of history FRED returns for four ICE BofA OAS series.
A series whose first print is after ``BACKTEST_PERIODS["FULL"]`` (2019-01-31)
is shorter than the backtest window and is not proposed as a model feature.
The weekly table still uses the latest HY OAS when FRED returned any.

For each ETF in Technology, Utilities / Infra / Clean Energy, Materials &
Mining, and Real Estate, the table has 1-week (5 sessions) and 4-week
(20 sessions) total returns minus VOO, the change in HY OAS (BAMLH0A0HYM2),
and the percent change in the HYG/IEF price ratio. A row is flagged
"equity up, credit wider" when the ETF beat VOO and HY OAS widened by more
than 10 bp over that same window.

FRED levels come from ``modules.data_ingestion._download_fred_levels``.
Prices are adjusted closes from yfinance. The report only prints and writes
a CSV. The scorer, optimizer, and workflows stay as they are.

  PYTHONPATH=. python scripts/credit_confirm_report.py
  PYTHONPATH=. python scripts/credit_confirm_report.py --output /tmp/credit_confirm.csv

ICE BofA OAS on FRED is in percent, so 0.10 is 10 bp. Run from the repo root
when using the default output path. The script needs network access for FRED
and Yahoo; tests pass synthetic frames instead.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import pandas as pd

import config
import modules.data_ingestion as data_ingestion

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "data" / "research"

# Request history from well before FULL so the year count is what FRED holds,
# not a slice that starts at the backtest.
FRED_HISTORY_START = "1990-01-01"

OAS_SERIES = (
    "BAMLC0A0CM",
    "BAMLH0A0HYM2",
    "BAMLC0A4CBBB",
    "BAMLC0A2CAA",
)
HY_OAS_SERIES = "BAMLH0A0HYM2"

SLEEVES = (
    "Technology",
    "Utilities / Infra / Clean Energy",
    "Materials & Mining",
    "Real Estate",
)

BENCHMARK = "VOO"
CREDIT_ETF = "HYG"
TREASURY_ETF = "IEF"

# Trading sessions. 5 and 20 are one week and four weeks on a US equity calendar.
WINDOWS = (("1w", 5), ("4w", 20))

# FRED OAS is percent. More than 10 bp means the rounded change exceeds 10.00.
HY_OAS_WIDEN_BP = 10.0
# Last OAS print may land on the prior business day. A longer gap is left blank.
OAS_MAX_STALE_DAYS = 5

FLAG = "equity up, credit wider"

COLUMNS = [
    "as_of",
    "sleeve",
    "ticker",
    "window",
    "sessions",
    "lookback_date",
    "etf_return",
    "voo_return",
    "excess_vs_voo",
    "hy_oas_change_bp",
    "hyg_ief_ratio_change",
    "flag",
]


def full_backtest_start() -> str:
    return str(config.BACKTEST_PERIODS["FULL"]["start"])


def sleeve_members(categories: dict | None = None) -> list[tuple[str, str]]:
    """(sleeve, ticker) in config order for the four sleeves."""
    book = config.ETF_CATEGORIES if categories is None else categories
    missing = [name for name in SLEEVES if name not in book]
    if missing:
        raise KeyError("ETF_CATEGORIES is missing sleeves: " + ", ".join(missing))
    rows: list[tuple[str, str]] = []
    for sleeve in SLEEVES:
        for ticker in book[sleeve]:
            rows.append((sleeve, str(ticker).upper()))
    return rows


def price_tickers(members: list[tuple[str, str]] | None = None) -> list[str]:
    ordered: list[str] = []
    for ticker in [name for _, name in (members or sleeve_members())] + [
        BENCHMARK,
        CREDIT_ETF,
        TREASURY_ETF,
    ]:
        if ticker not in ordered:
            ordered.append(ticker)
    return ordered


def price_download_start(today=None) -> str:
    """Calendar start that covers a 20-session lookback plus holidays."""
    day = pd.Timestamp.today().normalize() if today is None else pd.Timestamp(today).normalize()
    return (day - pd.Timedelta(days=180)).strftime("%Y-%m-%d")


def output_path_for(as_of: str, directory: Path | None = None) -> Path:
    folder = OUTPUT_DIR if directory is None else Path(directory)
    return folder / f"credit_confirm_{as_of}.csv"


def _empty_levels(series_id: str) -> pd.Series:
    series = pd.Series(dtype="float64")
    series.name = series_id
    return series


def fetch_oas_levels(start_date: str = FRED_HISTORY_START) -> dict[str, pd.Series]:
    """Daily OAS levels via the existing FRED helper. A failed id is empty."""
    out: dict[str, pd.Series] = {}
    for series_id in OAS_SERIES:
        try:
            out[series_id] = data_ingestion._download_fred_levels(series_id, start_date)
        except Exception as exc:  # noqa: BLE001 — one bad series still reports the rest
            print(f"FRED {series_id} failed: {exc}", file=sys.stderr)
            out[series_id] = _empty_levels(series_id)
    return out


def _history_label(series_id: str, levels: pd.Series) -> str:
    label = data_ingestion._fred_history_label(series_id, levels)
    if "years" not in label:
        return f"{label}, 0.00 years"
    return label


def _ends_at_or_after(levels: pd.Series, start_date: str) -> bool:
    clean = pd.to_numeric(levels, errors="coerce").dropna()
    if clean.empty:
        return False
    last = pd.Timestamp(clean.index.max()).to_period("M")
    start = pd.Period(pd.Timestamp(start_date), freq="M")
    return last >= start


def assess_series(
    series_id: str,
    levels: pd.Series,
    full_start: str | None = None,
) -> dict:
    """Years of FRED history, and whether the series may be a model feature."""
    full_start = full_backtest_start() if full_start is None else str(full_start)
    frame = levels if levels is not None else _empty_levels(series_id)
    label = _history_label(series_id, frame)
    covers = data_ingestion._covers_start(frame, full_start)
    reaches = _ends_at_or_after(frame, full_start)
    clean = pd.to_numeric(frame, errors="coerce").dropna()
    if clean.empty:
        verdict = "FRED returned no observations; not proposed as a model feature"
        propose = False
    elif not covers:
        verdict = (
            f"shorter than the FULL backtest window (starts {full_start}); "
            "not proposed as a model feature"
        )
        propose = False
    elif not reaches:
        verdict = (
            f"ends before the FULL backtest window (starts {full_start}); "
            "not proposed as a model feature"
        )
        propose = False
    else:
        verdict = (
            f"covers the FULL backtest window (starts {full_start}); "
            "eligible as a model feature"
        )
        propose = True
    return {
        "series_id": series_id,
        "label": label,
        "verdict": verdict,
        "propose_as_feature": propose,
    }


def format_history(rows: list[dict], full_start: str) -> str:
    lines = [f"FRED OAS history (FULL backtest window starts {full_start}):"]
    for row in rows:
        lines.append(f"  {row['label']}")
        lines.append(f"  {row['verdict']}")
    return "\n".join(lines)


def _normalize_index(index) -> pd.DatetimeIndex:
    idx = pd.to_datetime(index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    return pd.DatetimeIndex(idx).normalize()


def closes_from_download(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Adjusted close panel from a yfinance download frame."""
    if raw is None or len(raw) == 0:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        fields = set(raw.columns.get_level_values(0))
        if "Close" in fields:
            closes = raw["Close"].copy()
        elif "Close" in set(raw.columns.get_level_values(1)):
            closes = raw.xs("Close", axis=1, level=1).copy()
        else:
            return pd.DataFrame()
    else:
        if "Close" not in raw.columns:
            return pd.DataFrame()
        label = str(tickers[0]).upper() if len(tickers) == 1 else "CLOSE"
        closes = raw[["Close"]].rename(columns={"Close": label})
    closes.index = _normalize_index(closes.index)
    closes = closes.sort_index()
    closes = closes[~closes.index.duplicated(keep="last")]
    closes.columns = [str(column).upper() for column in closes.columns]
    return closes


def fetch_prices(tickers: list[str], start: str) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(
        tickers,
        start=start,
        interval="1d",
        auto_adjust=True,
        progress=False,
        group_by="column",
        threads=True,
    )
    return closes_from_download(raw, tickers)


def _prepare_prices(prices: pd.DataFrame) -> pd.DataFrame:
    if prices is None or len(prices) == 0:
        return pd.DataFrame()
    out = prices.copy()
    out.index = _normalize_index(out.index)
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    out.columns = [str(column).upper() for column in out.columns]
    return out


def _prepare_oas(levels: pd.Series | None) -> pd.Series:
    if levels is None or len(levels) == 0:
        return pd.Series(dtype="float64")
    series = pd.to_numeric(levels, errors="coerce").dropna()
    if series.empty:
        return pd.Series(dtype="float64")
    series = pd.Series(series.to_numpy(dtype="float64"), index=_normalize_index(series.index))
    series = series[~series.index.duplicated(keep="last")].sort_index()
    return series


def _resolve_as_of(prices: pd.DataFrame, oas: pd.Series) -> pd.Timestamp | None:
    if BENCHMARK not in prices.columns:
        return None
    voo_dates = prices[BENCHMARK].dropna().index
    if len(voo_dates) == 0:
        return None
    as_of = pd.Timestamp(voo_dates.max())
    if oas.empty:
        return as_of
    oas_last = pd.Timestamp(oas.index.max())
    if oas_last >= as_of:
        return as_of
    eligible = voo_dates[voo_dates <= oas_last]
    if len(eligible) == 0:
        return None
    return pd.Timestamp(eligible.max())


def _lookback_date(voo: pd.Series, as_of: pd.Timestamp, sessions: int) -> pd.Timestamp | None:
    idx = voo.dropna().index
    idx = idx[idx <= as_of]
    if len(idx) <= sessions:
        return None
    return pd.Timestamp(idx[-(sessions + 1)])


def _price_on(prices: pd.DataFrame, ticker: str, when: pd.Timestamp | None) -> float | None:
    if when is None or ticker not in prices.columns:
        return None
    series = prices[ticker]
    if when not in series.index or pd.isna(series.loc[when]):
        return None
    value = float(series.loc[when])
    if not math.isfinite(value) or value <= 0:
        return None
    return value


def _oas_on_or_before(oas: pd.Series, when: pd.Timestamp | None) -> float | None:
    if when is None or oas.empty:
        return None
    prior = oas.loc[:when]
    if prior.empty:
        return None
    stamp = pd.Timestamp(prior.index[-1])
    if (pd.Timestamp(when).normalize() - stamp.normalize()).days > OAS_MAX_STALE_DAYS:
        return None
    value = float(prior.iloc[-1])
    if not math.isfinite(value):
        return None
    return value


def _simple_return(now: float | None, then: float | None) -> float | None:
    if now is None or then is None or then == 0:
        return None
    return now / then - 1.0


def _ratio(credit: float | None, treasury: float | None) -> float | None:
    if credit is None or treasury is None or treasury == 0:
        return None
    return credit / treasury


def _round(value: float | None, digits: int) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), digits)


def _flag(excess: float | None, change_bp: float | None) -> str:
    if excess is None or change_bp is None:
        return ""
    if excess > 0 and change_bp > HY_OAS_WIDEN_BP:
        return FLAG
    return ""


def _window_row(
    prices: pd.DataFrame,
    oas: pd.Series,
    voo: pd.Series,
    sleeve: str,
    ticker: str,
    as_of: pd.Timestamp,
    window: str,
    sessions: int,
) -> dict:
    lookback = _lookback_date(voo, as_of, sessions)
    etf_ret = _simple_return(
        _price_on(prices, ticker, as_of),
        _price_on(prices, ticker, lookback),
    )
    voo_ret = _simple_return(
        _price_on(prices, BENCHMARK, as_of),
        _price_on(prices, BENCHMARK, lookback),
    )
    excess = None if etf_ret is None or voo_ret is None else etf_ret - voo_ret
    oas_now = _oas_on_or_before(oas, as_of)
    oas_then = _oas_on_or_before(oas, lookback)
    change_bp = None if oas_now is None or oas_then is None else (oas_now - oas_then) * 100.0
    ratio_change = _simple_return(
        _ratio(_price_on(prices, CREDIT_ETF, as_of), _price_on(prices, TREASURY_ETF, as_of)),
        _ratio(_price_on(prices, CREDIT_ETF, lookback), _price_on(prices, TREASURY_ETF, lookback)),
    )
    excess_r = _round(excess, 6)
    change_r = _round(change_bp, 2)
    return {
        "as_of": as_of.date().isoformat(),
        "sleeve": sleeve,
        "ticker": ticker,
        "window": window,
        "sessions": sessions,
        "lookback_date": None if lookback is None else lookback.date().isoformat(),
        "etf_return": _round(etf_ret, 6),
        "voo_return": _round(voo_ret, 6),
        "excess_vs_voo": excess_r,
        "hy_oas_change_bp": change_r,
        "hyg_ief_ratio_change": _round(ratio_change, 6),
        "flag": _flag(excess_r, change_r),
    }


def build_signal_table(
    prices: pd.DataFrame,
    hy_oas: pd.Series,
    *,
    members: list[tuple[str, str]] | None = None,
) -> pd.DataFrame:
    """One row per sleeve ETF and window. Flag text is empty when the rule misses."""
    frame = _prepare_prices(prices)
    oas = _prepare_oas(hy_oas)
    roster = sleeve_members() if members is None else [(s, str(t).upper()) for s, t in members]
    as_of = _resolve_as_of(frame, oas)
    if as_of is None:
        return pd.DataFrame(columns=COLUMNS)
    voo = frame[BENCHMARK].dropna()
    rows = [
        _window_row(frame, oas, voo, sleeve, ticker, as_of, window, sessions)
        for sleeve, ticker in roster
        for window, sessions in WINDOWS
    ]
    return pd.DataFrame(rows, columns=COLUMNS)


def format_short_table(table: pd.DataFrame) -> str:
    flagged = table.loc[
        table["flag"] == FLAG,
        [
            "sleeve",
            "ticker",
            "window",
            "excess_vs_voo",
            "hy_oas_change_bp",
            "hyg_ief_ratio_change",
            "flag",
        ],
    ]
    summary_rows = []
    for sleeve in dict.fromkeys(table["sleeve"].tolist()):
        block = table.loc[table["sleeve"] == sleeve]
        summary_rows.append(
            {
                "sleeve": sleeve,
                "names": int(block["ticker"].nunique()),
                "flagged_1w": int(((block["window"] == "1w") & (block["flag"] == FLAG)).sum()),
                "flagged_4w": int(((block["window"] == "4w") & (block["flag"] == FLAG)).sum()),
            }
        )
    summary = pd.DataFrame(summary_rows)
    lines = [
        summary.to_string(index=False),
        "",
        f"Flagged ({FLAG}): {len(flagged)}",
        "Rule: excess_vs_voo > 0 and hy_oas_change_bp > 10.",
    ]
    if flagged.empty:
        lines.append("(none)")
    else:
        lines.append(flagged.to_string(index=False))
    return "\n".join(lines)


def run_report(
    prices: pd.DataFrame,
    oas_levels: dict[str, pd.Series],
    *,
    output_path: Path | None = None,
    members: list[tuple[str, str]] | None = None,
    full_start: str | None = None,
) -> tuple[pd.DataFrame, Path | None]:
    """Print FRED history and the flag table. Write the CSV when HY OAS exists."""
    full_start = full_backtest_start() if full_start is None else str(full_start)
    history = [
        assess_series(series_id, oas_levels.get(series_id, _empty_levels(series_id)), full_start)
        for series_id in OAS_SERIES
    ]
    print(format_history(history, full_start))
    hy = oas_levels.get(HY_OAS_SERIES, _empty_levels(HY_OAS_SERIES))
    table = build_signal_table(prices, hy, members=members)
    if table.empty:
        print("No aligned VOO session; wrote nothing")
        return table, None
    if _prepare_oas(hy).empty:
        print(
            f"{HY_OAS_SERIES} has no observations; credit flags were not computed "
            "and the report was not written"
        )
        return table, None
    as_of = str(table["as_of"].iloc[0])
    path = Path(output_path) if output_path is not None else output_path_for(as_of)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    print(format_short_table(table))
    print(f"Wrote {path}")
    return table, path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="CSV path. Default is data/research/credit_confirm_<as-of>.csv",
    )
    parser.add_argument(
        "--history-start",
        default=FRED_HISTORY_START,
        help="Earliest date requested from FRED when measuring OAS history",
    )
    args = parser.parse_args(argv)
    levels = fetch_oas_levels(args.history_start)
    try:
        prices = fetch_prices(price_tickers(), price_download_start())
    except Exception as exc:  # noqa: BLE001 — history still prints; no CSV
        print(f"Price download failed: {exc}", file=sys.stderr)
        prices = pd.DataFrame()
    _table, path = run_report(prices, levels, output_path=args.output)
    return 0 if path is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
