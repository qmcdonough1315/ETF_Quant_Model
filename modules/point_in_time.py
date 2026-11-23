"""Point-in-time helpers for research / live decision inputs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import config

# Surviving names in ETF_CATEGORIES, plus any delisted rows added later.
DEFAULT_UNIVERSE_HISTORY = (
    Path(__file__).resolve().parents[1] / "data" / "etf_universe_history.csv"
)
MIN_LISTED_MONTHS = 12

_HISTORY_CACHE: dict[str, pd.DataFrame] = {}


def ken_french_asof(
    factors: pd.DataFrame,
    asof,
    lag_months: int | None = None,
) -> pd.DataFrame:
    """
    Point-in-time Ken French slice for a decision dated `asof`.

    Official monthly FF for calendar month T is typically released early in T+1,
    so a month-end T decision may only use factors through T - lag (default 1).
    """
    if factors.empty:
        return factors.copy()

    lag = (
        int(config.KEN_FRENCH_PUBLICATION_LAG_MONTHS)
        if lag_months is None
        else int(lag_months)
    )
    if lag < 0:
        raise ValueError("lag_months must be >= 0")

    out = factors.copy()
    if not isinstance(out.index, pd.PeriodIndex):
        out.index = pd.to_datetime(out.index).to_period("M")

    asof_period = asof if isinstance(asof, pd.Period) else pd.Period(asof, freq="M")
    cutoff = asof_period - lag
    return out.loc[:cutoff].copy()


def _naive_timestamps(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce")
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        parsed = parsed.dt.tz_convert("UTC").dt.tz_localize(None)
    return parsed.dt.normalize()


def _normalize_history(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"ticker", "inception_date", "delist_date"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"universe history missing columns: {sorted(missing)}")
    out = pd.DataFrame(
        {
            "ticker": frame["ticker"].astype(str).str.strip().str.upper(),
            "inception_date": _naive_timestamps(frame["inception_date"]),
            "delist_date": _naive_timestamps(frame["delist_date"]),
        }
    )
    out = out[out["ticker"].ne("") & out["ticker"].ne("NAN")]
    return out.drop_duplicates(subset="ticker", keep="first").reset_index(drop=True)


def _asof_timestamp(value) -> pd.Timestamp:
    if isinstance(value, pd.Period):
        ts = value.to_timestamp(how="end")
    else:
        ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError(f"invalid as-of date: {value!r}")
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts.normalize()


def load_etf_universe_history(path: str | Path | None = None) -> pd.DataFrame:
    """Load ticker, inception_date, delist_date. Blank delist_date → still listed."""
    csv_path = Path(path) if path is not None else DEFAULT_UNIVERSE_HISTORY
    key = str(csv_path.resolve())
    cached = _HISTORY_CACHE.get(key)
    if cached is not None:
        return cached.copy()
    frame = _normalize_history(pd.read_csv(csv_path))
    _HISTORY_CACHE[key] = frame
    return frame.copy()


def universe_asof(
    date,
    history: pd.DataFrame | None = None,
    *,
    min_listed_months: int = MIN_LISTED_MONTHS,
) -> list[str]:
    """
    Tickers listed at least `min_listed_months` before `date` and not yet delisted.

    A name is eligible when `inception_date <= date - min_listed_months` and
    `delist_date` is blank or strictly after `date`. Tickers absent from the
    history are not eligible. Delisted funds are not in the shipped file —
    add them from a survivorship-free source before treating results as
    free of survivorship bias.
    """
    if int(min_listed_months) < 0:
        raise ValueError("min_listed_months must be >= 0")
    frame = _normalize_history(history) if history is not None else load_etf_universe_history()
    asof = _asof_timestamp(date)
    cutoff = (asof - pd.DateOffset(months=int(min_listed_months))).normalize()
    listed = frame["inception_date"].notna() & (frame["inception_date"] <= cutoff)
    alive = frame["delist_date"].isna() | (frame["delist_date"] > asof)
    return frame.loc[listed & alive, "ticker"].sort_values().tolist()
