"""Point-in-time helpers for research / live decision inputs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import config

# Surviving names in ETF_CATEGORIES. Delisted names are merged from the seed file.
DEFAULT_UNIVERSE_HISTORY = (
    Path(__file__).resolve().parents[1] / "data" / "etf_universe_history.csv"
)
DEFAULT_DELISTED_UNIVERSE = (
    Path(__file__).resolve().parents[1] / "data" / "etf_universe_delisted.csv"
)
# The shipped delisted file is a handful of documented closures, not a
# survivorship-free universe. Leave this False until that file is replaced
# with a full dead-name list (CRSP via WRDS, or an equivalent).
SURVIVORSHIP_FILE_COMPLETE = False
MIN_LISTED_MONTHS = 12
DELISTED_COLUMNS = (
    "ticker",
    "name",
    "category",
    "inception_date",
    "delist_date",
    "source",
)

_HISTORY_CACHE: dict[str, pd.DataFrame] = {}
_DELIST_CACHE: dict[str, pd.DataFrame] = {}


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


def live_decision_asof(today=None) -> pd.Period:
    """Calendar month of a live decision.

    Ken French month T is published in T+1, and `ken_french_asof` then drops
    one more month. Dating the decision as this calendar month keeps every
    factor month published through the previous month. Dating it as
    `factors.index.max()` drops that newest published month again.
    """
    stamp = pd.Timestamp.today() if today is None else pd.Timestamp(today)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    if pd.isna(stamp):
        raise ValueError(f"invalid decision date: {today!r}")
    return stamp.to_period("M")


def _as_month(value) -> pd.Period | None:
    if value is None:
        return None
    if isinstance(value, pd.Period):
        return pd.Period(value, freq="M")
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    if pd.isna(stamp):
        return None
    return stamp.to_period("M")


def months_behind(latest, asof) -> int | None:
    """How many months `latest` sits before `asof`. None when either is missing."""
    latest_month = _as_month(latest)
    asof_month = _as_month(asof)
    if latest_month is None or asof_month is None:
        return None
    return (asof_month.year - latest_month.year) * 12 + (
        asof_month.month - latest_month.month
    )


def frame_latest_month(frame: pd.DataFrame | None) -> pd.Period | None:
    """Latest month from `attrs['latest_month']`, else the index."""
    if frame is None:
        return None
    tagged = frame.attrs.get("latest_month")
    if tagged is not None:
        parsed = _as_month(tagged)
        if parsed is not None:
            return parsed
    if len(frame.index) == 0:
        return None
    return _as_month(frame.index.max())


def frame_source(frame: pd.DataFrame | None) -> str:
    if frame is None:
        return "unknown"
    source = frame.attrs.get("source")
    if source in {"live", "wayback", "cache"}:
        return str(source)
    return "unknown"


def warn_stale_factors(factors: pd.DataFrame, asof, max_months: int | None = None) -> bool:
    """Warn when the newest factor month is more than `max_months` old.

    Age is measured against `asof` (the live decision month). Returns True
    when the warning fired.
    """
    limit = (
        int(config.FACTOR_STALE_AFTER_MONTHS)
        if max_months is None
        else int(max_months)
    )
    decision = _as_month(asof)
    latest = frame_latest_month(factors)
    age = months_behind(latest, decision)
    if latest is None or age is None:
        print(
            f"  • WARNING: Ken French factors have no month "
            f"(decision month {decision}); treating them as more than {limit} months old."
        )
        return True
    if age > limit:
        print(
            f"  • WARNING: latest factor month {latest} is {age} months old "
            f"(decision month {decision}); more than {limit} months."
        )
        return True
    return False


def data_staleness_records(
    factors: pd.DataFrame | None,
    macro: pd.DataFrame | None,
    asof,
    execution_date: str,
    *,
    factor_max_months: int | None = None,
    macro_max_months: int | None = None,
) -> list[dict]:
    """Supabase rows for inputs older than the live staleness limits.

    One row per stale dataset. `data_type` is `data_staleness`.
    `ticker_or_factor` is `factors:<source>` or `macro:<source>`.
    `value` is the month age versus `asof`, or None when the frame has no month.
    Factors are stale at more than 2 months; macro at more than 1 month.
    """
    factor_limit = (
        int(config.FACTOR_STALE_AFTER_MONTHS)
        if factor_max_months is None
        else int(factor_max_months)
    )
    macro_limit = (
        int(config.MACRO_STALE_AFTER_MONTHS)
        if macro_max_months is None
        else int(macro_max_months)
    )
    decision = _as_month(asof)
    rows: list[dict] = []
    for name, frame, limit in (
        ("factors", factors, factor_limit),
        ("macro", macro, macro_limit),
    ):
        latest = frame_latest_month(frame)
        age = months_behind(latest, decision)
        if age is None or age > limit:
            rows.append(
                {
                    "execution_date": execution_date,
                    "data_type": "data_staleness",
                    "ticker_or_factor": f"{name}:{frame_source(frame)}",
                    "value": None if age is None else float(age),
                }
            )
    return rows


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


def load_delist_events(path: str | Path | None = None) -> pd.DataFrame:
    """Delisted-fund rows, including liquidation_value when that column exists.

    Missing file → empty frame. Every present row needs a delist_date and a source.
    liquidation_value is the terminal NAV used for the delist month when known;
    a blank cell stays missing and the last traded close is left alone.
    """
    csv_path = Path(path) if path is not None else DEFAULT_DELISTED_UNIVERSE
    key = str(csv_path.resolve())
    cached = _DELIST_CACHE.get(key)
    if cached is not None:
        return cached.copy()

    columns = list(DELISTED_COLUMNS) + ["liquidation_value"]
    if not csv_path.exists():
        frame = pd.DataFrame(columns=columns)
        _DELIST_CACHE[key] = frame
        return frame.copy()

    raw = pd.read_csv(csv_path)
    missing = [col for col in DELISTED_COLUMNS if col not in raw.columns]
    if missing:
        raise ValueError(f"delisted universe missing columns: {missing}")
    frame = pd.DataFrame(
        {
            "ticker": raw["ticker"].astype(str).str.strip().str.upper(),
            "name": raw["name"].astype(str).str.strip(),
            "category": raw["category"].astype(str).str.strip(),
            "inception_date": _naive_timestamps(raw["inception_date"]),
            "delist_date": _naive_timestamps(raw["delist_date"]),
            "source": raw["source"].astype(str).str.strip(),
        }
    )
    if "liquidation_value" in raw.columns:
        frame["liquidation_value"] = pd.to_numeric(raw["liquidation_value"], errors="coerce")
    else:
        frame["liquidation_value"] = float("nan")
    frame = frame[frame["ticker"].ne("") & frame["ticker"].ne("NAN")].copy()
    undated = frame.loc[frame["delist_date"].isna(), "ticker"].tolist()
    if undated:
        raise ValueError(f"delisted universe rows missing delist_date: {undated}")
    unsourced = frame.loc[
        frame["source"].eq("") | frame["source"].str.lower().eq("nan"), "ticker"
    ].tolist()
    if unsourced:
        raise ValueError(f"delisted universe rows missing source: {unsourced}")
    frame = frame.drop_duplicates(subset="ticker", keep="first").reset_index(drop=True)
    _DELIST_CACHE[key] = frame
    return frame.copy()


def _prefer_delisted_rows(survivors: pd.DataFrame, delisted: pd.DataFrame) -> pd.DataFrame:
    """One row per ticker. A row that carries a delist_date wins over a blank one."""
    both = pd.concat([survivors, delisted], ignore_index=True)
    both = both.sort_values(
        ["ticker", "delist_date"], na_position="last", kind="mergesort"
    )
    both = both.drop_duplicates(subset="ticker", keep="first")
    return both.sort_values("ticker", kind="mergesort").reset_index(drop=True)


def load_etf_universe_history(
    path: str | Path | None = None,
    *,
    delisted_path: str | Path | None = None,
    include_delisted: bool = True,
) -> pd.DataFrame:
    """Load ticker, inception_date, delist_date. Blank delist_date → still listed.

    The default path merges `data/etf_universe_delisted.csv` into the survivor
    file. A closed fund is then eligible only once it has seasoned and only
    while `delist_date` is strictly after the decision date.
    """
    csv_path = Path(path) if path is not None else DEFAULT_UNIVERSE_HISTORY
    dead_path = None
    if include_delisted:
        dead_path = Path(delisted_path) if delisted_path is not None else DEFAULT_DELISTED_UNIVERSE
    key = f"{csv_path.resolve()}|{'' if dead_path is None else dead_path.resolve()}"
    cached = _HISTORY_CACHE.get(key)
    if cached is not None:
        return cached.copy()
    survivors = _normalize_history(pd.read_csv(csv_path))
    if dead_path is not None and dead_path.exists():
        merged = _prefer_delisted_rows(survivors, _normalize_history(load_delist_events(dead_path)))
    else:
        merged = survivors
    _HISTORY_CACHE[key] = merged
    return merged.copy()


def survivorship_complete(history: pd.DataFrame | None = None) -> bool:
    """True only when some name has a delist_date and the dead-name file is complete.

    A history with no delist_date is incomplete even if the file is marked
    complete. The shipped seed stays incomplete until SURVIVORSHIP_FILE_COMPLETE
    is flipped after a full CRSP/WRDS (or equivalent) load.
    """
    frame = _normalize_history(history) if history is not None else load_etf_universe_history()
    if not bool(frame["delist_date"].notna().any()):
        return False
    return bool(SURVIVORSHIP_FILE_COMPLETE)


def warn_incomplete_survivorship(history: pd.DataFrame | None = None) -> bool:
    """Print a warning when the backtest is not survivorship-free. Returns True if it warned."""
    frame = _normalize_history(history) if history is not None else load_etf_universe_history()
    if survivorship_complete(frame):
        return False
    n_delisted = int(frame["delist_date"].notna().sum())
    if n_delisted == 0:
        print(
            "WARNING: survivorship_complete=False. No delist_date is set in the "
            "merged universe history (data/etf_universe_history.csv + "
            "data/etf_universe_delisted.csv). The backtest only sees funds that "
            "are still listed, so results are biased toward survivors."
        )
    else:
        print(
            "WARNING: survivorship_complete=False. "
            f"The merged universe history has delist dates for {n_delisted} names, but "
            "data/etf_universe_delisted.csv is a partial seed, not a "
            "survivorship-free universe. Most dead funds are still missing, so "
            "results remain biased toward survivors."
        )
    return True


def category_for_ticker(ticker: str) -> str:
    """Sleeve label from ETF_CATEGORIES, else the delisted-file category, else Other."""
    key = str(ticker).strip().upper()
    known = config.ETF_CATEGORY_BY_TICKER.get(key)
    if known:
        return known
    events = load_delist_events()
    match = events.loc[events["ticker"] == key, "category"]
    if len(match):
        label = str(match.iloc[0]).strip()
        if label and label.lower() != "nan":
            return label
    return "Other"


def backtest_tickers(explicit: list[str] | None = None) -> list[str]:
    """Default walk-forward universe: live names plus the delisted seed.

    An explicit list (smoke mode, a caller-supplied universe) is used as given.
    """
    if explicit is not None:
        return [str(ticker).strip().upper() for ticker in explicit if str(ticker).strip()]
    seen: set[str] = set()
    out: list[str] = []
    extra = load_delist_events()["ticker"].tolist() if DEFAULT_DELISTED_UNIVERSE.exists() else []
    for ticker in list(config.ETF_POPULATION) + extra:
        key = str(ticker).strip().upper()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


def _delist_table(events: pd.DataFrame | None) -> pd.DataFrame:
    if events is None:
        events = load_delist_events()
    columns = ["ticker", "delist_date", "liquidation_value"]
    if events is None or len(events) == 0:
        return pd.DataFrame(columns=columns)
    missing = {"ticker", "delist_date"} - set(events.columns)
    if missing:
        raise ValueError(f"delist events missing columns: {sorted(missing)}")
    frame = pd.DataFrame(
        {
            "ticker": events["ticker"].astype(str).str.strip().str.upper(),
            "delist_date": _naive_timestamps(events["delist_date"]),
        }
    )
    if "liquidation_value" in events.columns:
        frame["liquidation_value"] = pd.to_numeric(events["liquidation_value"], errors="coerce")
    else:
        frame["liquidation_value"] = float("nan")
    frame = frame.dropna(subset=["delist_date"])
    return frame.drop_duplicates(subset="ticker", keep="first").reset_index(drop=True)


def _index_months(index: pd.Index) -> pd.PeriodIndex:
    """Calendar month of each bar. Monthly panels are labeled at month start or month end."""
    if isinstance(index, pd.PeriodIndex):
        return index.asfreq("M")
    stamps = pd.to_datetime(index)
    if isinstance(stamps, pd.DatetimeIndex) and stamps.tz is not None:
        stamps = stamps.tz_convert("UTC").tz_localize(None)
    return stamps.to_period("M")


def apply_delist_to_prices(
    prices: pd.DataFrame,
    events: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Drop prices after each name's delist month. Use liquidation NAV on that month when known.

    Bars are monthly. A print belongs to the delist month when its timestamp falls
    in that calendar month, whether the label is the first day or the last day.
    Later months become NaN. When liquidation_value is present, it replaces the
    last price inside the delist month so the last return is liquidation / prior - 1.
    """
    if prices is None or not isinstance(prices, pd.DataFrame) or prices.empty:
        return prices
    table = _delist_table(events)
    if table.empty:
        return prices.copy()
    out = prices.copy()
    months = _index_months(out.index)
    lookup = table.set_index("ticker")
    for col in list(out.columns):
        key = str(col).strip().upper()
        if key not in lookup.index:
            continue
        delist = pd.Timestamp(lookup.at[key, "delist_date"])
        if pd.isna(delist):
            continue
        delist_month = delist.to_period("M")
        in_month = months == delist_month
        after = months > delist_month
        liquidation = lookup.at[key, "liquidation_value"]
        if pd.notna(liquidation) and in_month.any():
            labels = out.index[in_month]
            if len(labels):
                out.loc[labels[-1], col] = float(liquidation)
        if after.any():
            out.loc[after, col] = float("nan")
    return out


def apply_delist_to_returns(
    returns: pd.DataFrame,
    events: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """NaN return months strictly after each name's delist month.

    The delist month itself is kept. A liquidation NAV is a price, so it is
    applied in apply_delist_to_prices before returns are computed. This clip
    still ends a return panel that was built without that step.
    """
    if returns is None or not isinstance(returns, pd.DataFrame) or returns.empty:
        return returns
    table = _delist_table(events)
    if table.empty:
        return returns.copy()
    out = returns.copy()
    months = _index_months(out.index)
    lookup = table.set_index("ticker")
    for col in list(out.columns):
        key = str(col).strip().upper()
        if key not in lookup.index:
            continue
        delist = pd.Timestamp(lookup.at[key, "delist_date"])
        if pd.isna(delist):
            continue
        after = months > delist.to_period("M")
        if after.any():
            out.loc[after, col] = float("nan")
    return out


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
    history are not eligible. The default history merges
    `data/etf_universe_delisted.csv`, so a closed fund is in the universe from
    its seasoned inception through the day before `delist_date`. That seed is
    not a complete dead-name list; survivorship_complete stays false until it is.
    """
    if int(min_listed_months) < 0:
        raise ValueError("min_listed_months must be >= 0")
    frame = _normalize_history(history) if history is not None else load_etf_universe_history()
    asof = _asof_timestamp(date)
    cutoff = (asof - pd.DateOffset(months=int(min_listed_months))).normalize()
    listed = frame["inception_date"].notna() & (frame["inception_date"] <= cutoff)
    alive = frame["delist_date"].isna() | (frame["delist_date"] > asof)
    return frame.loc[listed & alive, "ticker"].sort_values().tolist()


_WARNED_VINTAGE_GAPS: set[str] = set()


def _warn_vintage_once(key: str, message: str) -> None:
    if key in _WARNED_VINTAGE_GAPS:
        return
    _WARNED_VINTAGE_GAPS.add(key)
    print(message)


def _decision_deadline(current_date) -> pd.Timestamp:
    """
    Last calendar day whose releases are known at `current_date`.

    Walk-forward bars are monthly and labeled on day 1 (Period.to_timestamp).
    A day-1 timestamp or a monthly Period is the decision at that month-end,
    so a release later in the same month counts. Any other timestamp is used
    as that calendar date.
    """
    if isinstance(current_date, pd.Period):
        ts = current_date.to_timestamp(how="end")
    else:
        ts = pd.Timestamp(current_date)
    if pd.isna(ts):
        raise ValueError(f"invalid as-of date: {current_date!r}")
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    ts = ts.normalize()
    if bool(ts.is_month_start):
        ts = (ts + pd.offsets.MonthEnd(0)).normalize()
    return ts


def _slice_market(market: pd.DataFrame | None, current_date) -> pd.DataFrame | None:
    if market is None:
        return None
    return market.loc[:current_date].copy()


def _coerce_vintages(vintages: pd.DataFrame | None) -> pd.DataFrame:
    columns = ["series_id", "date", "realtime_start", "value"]
    if vintages is None or len(vintages) == 0:
        return pd.DataFrame(columns=columns)
    frame = vintages.copy()
    rename = {}
    if "observation_date" in frame.columns and "date" not in frame.columns:
        rename["observation_date"] = "date"
    if "series" in frame.columns and "series_id" not in frame.columns:
        rename["series"] = "series_id"
    if rename:
        frame = frame.rename(columns=rename)
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"vintages missing columns: {sorted(missing)}")
    frame["series_id"] = frame["series_id"].astype(str).str.strip().str.upper()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["realtime_start"] = pd.to_datetime(frame["realtime_start"], errors="coerce")
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    allowed = set(getattr(config, "MACRO_VINTAGE_SERIES", ("CPIAUCSL", "M2SL", "INDPRO")))
    frame = frame.loc[frame["series_id"].isin(allowed)]
    frame = frame.dropna(subset=["series_id", "date", "realtime_start", "value"])
    return frame.reset_index(drop=True)


def _prints_known_at(vintages: pd.DataFrame, deadline: pd.Timestamp) -> pd.DataFrame:
    """Latest print of each observation whose realtime_start is on or before deadline."""
    decision_period = deadline.to_period("M")
    known = vintages.loc[
        (vintages["realtime_start"] <= deadline)
        & (vintages["date"].dt.to_period("M") <= decision_period)
    ].copy()
    if known.empty:
        return known
    known = known.reset_index(drop=True)
    picked = known.groupby(["series_id", "date"], sort=False)["realtime_start"].idxmax()
    return known.loc[picked].reset_index(drop=True)


def _vintage_feature_frame(prints: pd.DataFrame) -> pd.DataFrame:
    """Monthly model columns. Revised series that are growth rates use pct_change of the as-of level."""
    if prints.empty:
        return pd.DataFrame()
    levels = prints.copy()
    levels["period"] = levels["date"].dt.to_period("M")
    levels = levels.sort_values(["series_id", "period", "date", "realtime_start"])
    levels = levels.drop_duplicates(["series_id", "period"], keep="last")
    wide = levels.pivot(index="period", columns="series_id", values="value").sort_index()
    renamed = wide.rename(
        columns={
            sid: config.MACRO_FRED_SERIES[sid]
            for sid in wide.columns
            if sid in config.MACRO_FRED_SERIES
        }
    )
    pct_cols = [col for col in renamed.columns if col in config.MACRO_PCT_CHANGE_COLS]
    level_cols = [col for col in renamed.columns if col not in config.MACRO_PCT_CHANGE_COLS]
    parts: list[pd.DataFrame] = []
    if pct_cols:
        parts.append(renamed[pct_cols].pct_change())
    if level_cols:
        parts.append(renamed[level_cols])
    if not parts:
        return pd.DataFrame(index=renamed.index)
    changes = pd.concat(parts, axis=1).sort_index()
    return changes.dropna(how="all")


def _align_features(changes: pd.DataFrame, index: pd.Index) -> pd.DataFrame:
    if isinstance(index, pd.PeriodIndex):
        if changes.empty:
            return pd.DataFrame(index=index, columns=changes.columns)
        return changes.reindex(index)
    if changes.empty:
        return pd.DataFrame(index=index, columns=changes.columns)
    target_periods = pd.to_datetime(pd.Index(index)).to_period("M")
    aligned = changes.copy()
    aligned.index = pd.PeriodIndex(aligned.index, freq="M")
    aligned = aligned.reindex(target_periods)
    aligned.index = index
    return aligned


def macro_asof(
    vintages: pd.DataFrame,
    current_date,
    market: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Point-in-time macro frame for a decision dated `current_date`.

    CPIAUCSL, M2SL, and INDPRO come from ALFRED `vintages`: the latest print
    with realtime_start on or before the decision date. A revision published
    after that date is not used. The first release is what remains until a
    later print is inside the window.

    Unrevised market series (yield curve, credit, stress, dollar, oil, real
    yield, VIX) are copied from `market.loc[:current_date]` when `market` is
    given. Pass the revised FRED frame from fetch_macro_indicators there.

    An empty vintage frame leaves those revised columns on the market slice
    and prints a warning. Callers that only want the vintage columns can omit
    `market`.
    """
    sliced = _slice_market(market, current_date)
    deadline = _decision_deadline(current_date)
    normalized = _coerce_vintages(vintages)
    if normalized.empty:
        _warn_vintage_once(
            "missing-vintages",
            "WARNING: No ALFRED vintages loaded. CPIAUCSL, M2SL, and INDPRO use "
            "revised FRED values through current_date, so a revision published "
            "after the decision date is still visible. Set FRED_API_KEY and cache "
            "data/macro_vintages.csv via fetch_macro_vintages.",
        )
        if sliced is None:
            return pd.DataFrame()
        return sliced

    changes = _vintage_feature_frame(_prints_known_at(normalized, deadline))
    if len(changes):
        changes = changes.loc[: deadline.to_period("M")]
    if sliced is None:
        out = changes.copy()
        if isinstance(out.index, pd.PeriodIndex):
            out.index = out.index.to_timestamp(how="start")
        return out

    out = sliced.copy()
    aligned = _align_features(changes, out.index)
    known_ids = set(normalized["series_id"])
    for series_id in config.MACRO_VINTAGE_SERIES:
        column = config.MACRO_FRED_SERIES.get(series_id)
        if column is None:
            continue
        if column in aligned.columns:
            out[column] = aligned[column]
        elif series_id in known_ids and column in out.columns:
            # Vintage history exists, but nothing in it had been published yet.
            out[column] = float("nan")
        elif column in out.columns:
            _warn_vintage_once(
                f"missing-{series_id}",
                f"WARNING: ALFRED vintages have no {series_id} rows. "
                f"{column} still uses revised FRED values.",
            )
    return out
