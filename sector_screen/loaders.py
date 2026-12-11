"""Price and FRED loaders with a local CSV cache.

Live data comes from Yahoo (adjusted daily closes) and keyless FRED through
``modules.data_ingestion._download_fred_levels``. Each successful download is
merged into the cache; a failed download falls back to the cache. Callers
always cut the result at the as-of date, so the cache can hold later rows.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

import pandas as pd

from sector_screen import universe

LIVE = "live"
CACHE = "cache"
MISSING = "missing"

PRICES_CACHE_NAME = "prices.csv"


def _normalize_index(index) -> pd.DatetimeIndex:
    idx = pd.to_datetime(index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    return pd.DatetimeIndex(idx).normalize()


def clean_prices(prices: pd.DataFrame | None) -> pd.DataFrame:
    if prices is None or len(prices) == 0:
        return pd.DataFrame()
    out = prices.copy()
    out.index = _normalize_index(out.index)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out.columns = [str(c).upper() for c in out.columns]
    out = out.apply(pd.to_numeric, errors="coerce")
    return out.dropna(how="all", axis=1)


def closes_from_download(raw: pd.DataFrame | None, tickers: list[str]) -> pd.DataFrame:
    """Adjusted close panel from a yfinance download frame."""
    if raw is None or len(raw) == 0:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" in set(raw.columns.get_level_values(0)):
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
    return clean_prices(closes)


def download_prices(tickers: list[str], start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Yahoo adjusted daily closes for [start, end] inclusive."""
    import yfinance as yf

    raw = yf.download(
        tickers,
        start=start.strftime("%Y-%m-%d"),
        # yfinance treats end as exclusive.
        end=(end + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        interval="1d",
        auto_adjust=True,
        progress=False,
        group_by="column",
        threads=True,
    )
    return closes_from_download(raw, tickers)


def download_fred(series_id: str, start: pd.Timestamp) -> pd.Series:
    import modules.data_ingestion as data_ingestion

    return data_ingestion._download_fred_levels(series_id, start.strftime("%Y-%m-%d"))


def _read_prices_cache(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        raw = pd.read_csv(path, index_col=0)
    except Exception as exc:  # noqa: BLE001 — a bad cache is the same as no cache
        print(f"WARNING: could not read {path}: {exc}", file=sys.stderr)
        return pd.DataFrame()
    return clean_prices(raw)


def merge_price_columns(live: pd.DataFrame, cached: pd.DataFrame) -> pd.DataFrame:
    """Take each ticker wholly from live when live has it, else from the cache.

    Columns are not mixed cell by cell: Yahoo rescales adjusted history after
    each dividend, so splicing two downloads of one ticker would put a false
    return at the seam.
    """
    columns = list(dict.fromkeys(list(live.columns) + list(cached.columns)))
    parts = {}
    for column in columns:
        if column in live.columns and live[column].notna().any():
            parts[column] = live[column]
        elif column in cached.columns:
            parts[column] = cached[column]
    if not parts:
        return pd.DataFrame()
    return clean_prices(pd.DataFrame(parts))


def load_prices(
    tickers: list[str],
    asof: pd.Timestamp,
    cache_dir: Path,
    *,
    offline: bool = False,
    downloader: Callable[..., pd.DataFrame] = download_prices,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Closes on or before ``asof`` and the source of each ticker."""
    cache_path = Path(cache_dir) / PRICES_CACHE_NAME
    cached = _read_prices_cache(cache_path)
    live = pd.DataFrame()
    if not offline:
        start = asof - pd.Timedelta(days=universe.PRICE_HISTORY_DAYS)
        try:
            live = clean_prices(downloader(tickers, start, asof))
        except Exception as exc:  # noqa: BLE001 — fall back to the cache
            print(f"WARNING: price download failed ({exc}); using cache", file=sys.stderr)
            live = pd.DataFrame()
    merged = merge_price_columns(live, cached)
    if not live.empty:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(cache_path, index_label="date")
    sources: dict[str, str] = {}
    for ticker in tickers:
        if ticker in live.columns and live[ticker].notna().any():
            sources[ticker] = LIVE
        elif ticker in cached.columns and cached[ticker].notna().any():
            sources[ticker] = CACHE
        else:
            sources[ticker] = MISSING
    if merged.empty:
        return merged, sources
    present = [t for t in tickers if t in merged.columns]
    return merged.loc[merged.index <= asof, present], sources


def _fred_cache_path(cache_dir: Path, series_id: str) -> Path:
    return Path(cache_dir) / f"fred_{series_id}.csv"


def _read_fred_cache(path: Path) -> pd.Series:
    if not path.exists():
        return pd.Series(dtype="float64")
    try:
        raw = pd.read_csv(path, index_col=0)
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: could not read {path}: {exc}", file=sys.stderr)
        return pd.Series(dtype="float64")
    if raw.empty:
        return pd.Series(dtype="float64")
    return clean_series(raw.iloc[:, 0])


def clean_series(levels: pd.Series | None) -> pd.Series:
    if levels is None or len(levels) == 0:
        return pd.Series(dtype="float64")
    series = pd.to_numeric(levels, errors="coerce")
    series = pd.Series(series.to_numpy(dtype="float64"), index=_normalize_index(series.index))
    series = series[~series.index.duplicated(keep="last")].sort_index()
    return series.dropna()


def load_fred(
    series_id: str,
    asof: pd.Timestamp,
    cache_dir: Path,
    *,
    offline: bool = False,
    downloader: Callable[..., pd.Series] = download_fred,
) -> tuple[pd.Series, str]:
    """Observations dated on or before ``asof`` and their source."""
    path = _fred_cache_path(cache_dir, series_id)
    cached = _read_fred_cache(path)
    live = pd.Series(dtype="float64")
    if not offline:
        start = asof - pd.Timedelta(days=universe.PRICE_HISTORY_DAYS)
        try:
            live = clean_series(downloader(series_id, start))
        except Exception as exc:  # noqa: BLE001 — one bad series must not stop the run
            print(f"WARNING: FRED {series_id} failed ({exc}); using cache", file=sys.stderr)
            live = pd.Series(dtype="float64")
    if not live.empty:
        # FRED market series are not revised, so newer prints simply win.
        merged = live.combine_first(cached) if not cached.empty else live
        path.parent.mkdir(parents=True, exist_ok=True)
        merged.rename(series_id).to_csv(path, index_label="date")
        source = LIVE
    elif not cached.empty:
        merged = cached
        source = CACHE
    else:
        return pd.Series(dtype="float64"), MISSING
    merged = merged.loc[merged.index <= asof]
    if merged.empty:
        return merged, MISSING
    return merged, source
