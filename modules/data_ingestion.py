import io
import json
import os
import zipfile
from datetime import datetime
from typing import Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd
import pandas_datareader.data as web
import yfinance as yf

import config
from modules.point_in_time import (
    apply_delist_to_prices,
    apply_delist_to_returns,
    live_decision_asof,
)

CACHE_DIR = "data"
os.makedirs(CACHE_DIR, exist_ok=True)

FACTORS_CACHE_PATH = os.path.join(CACHE_DIR, "fama_french_factors.csv")
MACRO_CACHE_PATH = os.path.join(CACHE_DIR, "macro_indicators.csv")
MACRO_VINTAGES_CACHE_PATH = os.path.join(CACHE_DIR, "macro_vintages.csv")
MACRO_VINTAGE_SOURCE_LIVE = "alfred_live"
MACRO_VINTAGE_SOURCE_CACHE = "alfred_cache"
MACRO_VINTAGE_SOURCE_REVISED = "revised_fallback"
MACRO_VINTAGE_SOURCES = frozenset(
    {
        MACRO_VINTAGE_SOURCE_LIVE,
        MACRO_VINTAGE_SOURCE_CACHE,
        MACRO_VINTAGE_SOURCE_REVISED,
    }
)
FRED_SERIES_OBSERVATIONS_URL = "https://api.stlouisfed.org/fred/series/observations"
VINTAGE_COLUMNS = ["series_id", "date", "realtime_start", "realtime_end", "value"]

KEN_FRENCH_FF5_ZIP = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Research_Data_5_Factors_2x3_CSV.zip"
)
KEN_FRENCH_MOM_ZIP = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Momentum_Factor_CSV.zip"
)
WAYBACK_CDX = "https://web.archive.org/cdx/search/cdx"
_USER_AGENT = "QuirkMacroETFQuant/1.0 (+https://github.com/qmcdonough1315/ETF_Quant_Model)"


def _drop_unfinished_calendar_month(
    frame: pd.DataFrame,
    today=None,
) -> pd.DataFrame:
    """Drop the last row when its period is the current calendar month.

    Yahoo `interval="1mo"` includes the unfinished month. That partial bar
    feeds volatility and covariance if it stays in the panel.
    """
    if frame.empty:
        return frame
    last = frame.index[-1]
    last_month = last if isinstance(last, pd.Period) else pd.Timestamp(last).to_period("M")
    if last_month == live_decision_asof(today):
        return frame.iloc[:-1].copy()
    return frame


def fetch_etf_returns(tickers: list, start_date: str = "1996-01-01") -> pd.DataFrame:
    print(f"📥 Fetching ETF returns starting from {start_date}...")
    raw_data = yf.download(tickers, start=start_date, interval="1mo", auto_adjust=True, progress=False)
    prices = raw_data['Close'] if isinstance(raw_data.columns, pd.MultiIndex) else (raw_data['Close'] if 'Close' in raw_data else raw_data)
    if isinstance(prices, pd.Series):
        prices = prices.to_frame()
    # End a closed fund in its delist month, using liquidation NAV when the file has one.
    prices = apply_delist_to_prices(prices)
    monthly_returns = prices.dropna(how='all', axis=1).pct_change().dropna(how='all')
    monthly_returns.index = pd.to_datetime(monthly_returns.index).to_period('M')
    return apply_delist_to_returns(_drop_unfinished_calendar_month(monthly_returns))


def _http_get(url: str, timeout: int = 60) -> bytes:
    req = Request(url, headers={"User-Agent": _USER_AGENT})
    with urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _wayback_closest_url(original_url: str) -> Optional[str]:
    """Return a Wayback replay URL for the latest successful snapshot of original_url."""
    from urllib.parse import quote

    query = (
        f"{WAYBACK_CDX}?url={quote(original_url, safe='')}&output=json"
        f"&filter=statuscode:200&limit=1&sort=reverse"
    )
    try:
        raw = _http_get(query, timeout=30)
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        print(f"  • Wayback CDX lookup failed: {exc}")
        return None

    try:
        import json

        rows = json.loads(raw.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        print(f"  • Wayback CDX parse failed: {exc}")
        return None

    if not isinstance(rows, list) or len(rows) < 2:
        return None
    # CDX rows: [urlkey, timestamp, original, mimetype, statuscode, digest, length]
    timestamp = rows[1][1]
    original = rows[1][2]
    return f"https://web.archive.org/web/{timestamp}id_/{original}"


def _download_ken_french_zip(
    url: str,
    source_out: list[str] | None = None,
) -> bytes:
    """Download a Ken French zip, falling back to Wayback when Dartmouth is down.

    When `source_out` is given, one label is appended: "live" for a direct
    Dartmouth response, "wayback" for a Wayback replay (CDX or year alias).
    Callers that omit it keep the previous return value.
    """

    def _note(label: str) -> None:
        if source_out is not None:
            source_out.append(label)

    errors: list[str] = []
    try:
        payload = _http_get(url)
        _note("live")
        return payload
    except Exception as exc:  # noqa: BLE001
        errors.append(f"direct: {exc}")

    wayback = _wayback_closest_url(url)
    if wayback:
        try:
            print(f"  • Ken French direct fetch failed; using Wayback: {wayback}")
            payload = _http_get(wayback)
            _note("wayback")
            return payload
        except Exception as exc:  # noqa: BLE001
            errors.append(f"wayback: {exc}")

    # Last-chance alias that often resolves to a recent capture.
    alias = f"https://web.archive.org/web/2026/{url}"
    try:
        print("  • Trying Wayback year alias for Ken French zip...")
        payload = _http_get(alias)
        _note("wayback")
        return payload
    except Exception as exc:  # noqa: BLE001
        errors.append(f"wayback-alias: {exc}")

    raise RuntimeError("; ".join(errors))


_PROVENANCE_SOURCES = frozenset({"live", "wayback", "cache"})


def _attach_provenance(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    """Tag a fetched frame with its channel and latest month.

    `source` is one of live, wayback, cache. `latest_month` is a monthly Period.
    """
    if source not in _PROVENANCE_SOURCES:
        raise ValueError(f"source must be one of {sorted(_PROVENANCE_SOURCES)}")
    out = frame.copy()
    latest = None
    if len(out.index):
        last = out.index.max()
        latest = last if isinstance(last, pd.Period) else pd.Timestamp(last).to_period("M")
    out.attrs["source"] = source
    out.attrs["latest_month"] = latest
    return out


def _factor_download_source(labels: list[str]) -> str:
    """live only when every zip came from Dartmouth; otherwise wayback."""
    if labels and all(label == "live" for label in labels):
        return "live"
    return "wayback"


def _parse_ken_french_monthly_csv(csv_bytes: bytes) -> pd.DataFrame:
    """
    Parse the monthly block from a Ken French factor CSV (zip member contents).

    Ken French files include a prose header, a monthly table, a blank line, then
    an annual table. We keep only the first (monthly) table.
    """
    text = csv_bytes.decode("utf-8", errors="replace")
    lines = text.splitlines()
    header_idx = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped.startswith(","):
            continue
        cols = [c.strip() for c in stripped.split(",")[1:]]
        joined = "|".join(cols).lower()
        if "mkt-rf" in joined or joined.startswith("mom"):
            header_idx = i
            break
    if header_idx is None:
        raise ValueError("Could not locate Ken French monthly header row")

    header = [c.strip() for c in lines[header_idx].split(",")]
    rows: list[list[str]] = []
    for line in lines[header_idx + 1 :]:
        if not line.strip():
            break
        rows.append([c.strip() for c in line.split(",")])

    df = pd.DataFrame(rows, columns=header)
    # First column is YYYYMM with an empty header name.
    date_col = df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col], format="%Y%m")
    df = df.set_index(date_col)
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(how="all")
    return df


def _factors_from_zip_bytes(ff5_zip: bytes, mom_zip: bytes) -> pd.DataFrame:
    def _first_csv(zbytes: bytes) -> bytes:
        with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
            names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not names:
                raise ValueError("Ken French zip contained no CSV")
            return zf.read(names[0])

    ff5 = _parse_ken_french_monthly_csv(_first_csv(ff5_zip))
    mom = _parse_ken_french_monthly_csv(_first_csv(mom_zip))
    factors = ff5.join(mom, how="inner").rename(
        columns={"Mkt-RF": "Mkt_RF", "Mom   ": "WML", "Mom": "WML"}
    )
    # Collapse any residual Mom* column name variants.
    rename_mom = {c: "WML" for c in factors.columns if c.strip().lower().startswith("mom")}
    if rename_mom:
        factors = factors.rename(columns=rename_mom)
    factors = factors / 100.0
    factors.index = pd.to_datetime(factors.index).to_period("M")
    return factors


def _normalize_cached_factors(df: pd.DataFrame) -> pd.DataFrame:
    """Accept either canonical or legacy Beta_* cache column names."""
    out = df.copy()
    if "Date" in out.columns:
        out["Date"] = pd.to_datetime(out["Date"])
        out = out.set_index("Date")
    out.index = pd.to_datetime(out.index).to_period("M")
    legacy = {
        "Beta_Mkt": "Mkt_RF",
        "Beta_SMB": "SMB",
        "Beta_HML": "HML",
        "Beta_RMW": "RMW",
        "Beta_CMA": "CMA",
        "Beta_WML": "WML",
        "Mkt-RF": "Mkt_RF",
        "Mom": "WML",
        "Mom   ": "WML",
    }
    out = out.rename(columns={k: v for k, v in legacy.items() if k in out.columns})
    return out.sort_index()


def _save_factors_cache(factors: pd.DataFrame) -> None:
    cache = factors.copy()
    cache = cache.reset_index()
    cache.rename(columns={cache.columns[0]: "Date"}, inplace=True)
    cache["Date"] = cache["Date"].astype(str)
    cache.to_csv(FACTORS_CACHE_PATH, index=False)
    print(f"  • Wrote Ken French cache → {FACTORS_CACHE_PATH} (through {factors.index.max()})")


def _load_factors_cache(start_date: str) -> pd.DataFrame:
    if not os.path.exists(FACTORS_CACHE_PATH):
        raise FileNotFoundError(FACTORS_CACHE_PATH)
    raw = pd.read_csv(FACTORS_CACHE_PATH)
    factors = _normalize_cached_factors(raw)
    start = pd.Period(pd.Timestamp(start_date), freq="M")
    return factors.loc[factors.index >= start]


def fetch_ken_french_factors(start_date: str = "1996-01-01") -> pd.DataFrame:
    """
    Fetch Fama–French 5 + momentum.

    Order: pandas_datareader (Dartmouth) → direct/Wayback zip → local CSV cache.
    Successful remote pulls refresh data/fama_french_factors.csv.
    """
    print("📥 Fetching Ken French Factors...")
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    errors: list[str] = []

    # 1) Canonical pandas_datareader path (works when Dartmouth is healthy).
    try:
        ff5 = web.DataReader("F-F_Research_Data_5_Factors_2x3", "famafrench", start=start_dt)[0]
        ff_mom = web.DataReader("F-F_Momentum_Factor", "famafrench", start=start_dt)[0]
        factors = ff5.join(ff_mom, how="inner").rename(
            columns={"Mkt-RF": "Mkt_RF", "Mom   ": "WML", "Mom": "WML"}
        )
        factors = factors / 100.0
        factors.index = factors.index.to_timestamp().to_period("M")
        _save_factors_cache(factors)
        return _attach_provenance(factors, "live")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"pandas_datareader: {exc}")
        print(f"  • pandas_datareader Ken French failed: {exc}")

    # 2) Direct zip / Wayback Machine (Dartmouth SSL/502 outages).
    try:
        ff5_sources: list[str] = []
        mom_sources: list[str] = []
        ff5_zip = _download_ken_french_zip(KEN_FRENCH_FF5_ZIP, source_out=ff5_sources)
        mom_zip = _download_ken_french_zip(KEN_FRENCH_MOM_ZIP, source_out=mom_sources)
        factors = _factors_from_zip_bytes(ff5_zip, mom_zip)
        start_period = pd.Period(pd.Timestamp(start_date), freq="M")
        factors = factors.loc[factors.index >= start_period]
        _save_factors_cache(factors)
        source = _factor_download_source([*ff5_sources, *mom_sources])
        print(f"  • Ken French zip/Wayback OK through {factors.index.max()} ({source})")
        return _attach_provenance(factors, source)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"zip/wayback: {exc}")
        print(f"  • Ken French zip/Wayback failed: {exc}")

    # 3) Local cache last resort (keeps Sunday runs from hard-failing on host outages).
    try:
        factors = _load_factors_cache(start_date)
        print(
            f"  • Using local Ken French cache through {factors.index.max()} "
            f"({FACTORS_CACHE_PATH})"
        )
        return _attach_provenance(factors, "cache")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"cache: {exc}")

    raise RuntimeError("Ken French factor fetch failed: " + " | ".join(errors))


def fetch_macro_indicators(start_date: str = "1996-01-01") -> pd.DataFrame:
    print("📥 Fetching Macroeconomic Indicators from FRED...")
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")

    # Get the FRED tickers from config
    fred_series = config.MACRO_FRED_SERIES
    tickers = list(fred_series.keys())

    try:
        # Download data from FRED
        macro_raw = web.DataReader(tickers, "fred", start_dt)

        # Rename columns to human-readable names based on config dictionary
        macro_raw = macro_raw.rename(columns=fred_series)

        # Convert daily/weekly data to end-of-month frequency to match ETF/Factor data
        macro_monthly = macro_raw.resample('ME').last()
        macro_monthly.index = macro_monthly.index.to_period('M')

        # Apply percentage changes to specific columns (e.g., inflation, money supply)
        for col in config.MACRO_PCT_CHANGE_COLS:
            if col in macro_monthly.columns:
                macro_monthly[col] = macro_monthly[col].pct_change()

        out = macro_monthly.dropna()
        cache = out.reset_index()
        cache.rename(columns={cache.columns[0]: "DATE"}, inplace=True)
        cache.to_csv(MACRO_CACHE_PATH, index=False)
        return _attach_provenance(out, "live")
    except Exception as exc:  # noqa: BLE001
        print(f"  • FRED fetch failed: {exc}")
        if not os.path.exists(MACRO_CACHE_PATH):
            raise
        raw = pd.read_csv(MACRO_CACHE_PATH)
        date_col = "DATE" if "DATE" in raw.columns else raw.columns[0]
        raw[date_col] = pd.to_datetime(raw[date_col])
        raw = raw.set_index(date_col).sort_index()
        # Legacy cache is daily FRED levels; newer cache is already monthly.
        if len(raw) > 40 * (raw.index.max().year - raw.index.min().year + 1):
            raw = raw.resample("ME").last()
            for col in config.MACRO_PCT_CHANGE_COLS:
                if col in raw.columns:
                    raw[col] = raw[col].pct_change()
        raw.index = raw.index.to_period("M")
        print(f"  • Using local macro cache through {raw.index.max()} ({MACRO_CACHE_PATH})")
        return _attach_provenance(raw.dropna(), "cache")


def _empty_vintage_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=VINTAGE_COLUMNS)


def _vintage_series_ids() -> list[str]:
    series = getattr(config, "MACRO_VINTAGE_SERIES", ("CPIAUCSL", "M2SL", "INDPRO"))
    return [str(sid).strip().upper() for sid in series]


def _redact_secret(text: str, secret: str) -> str:
    if secret:
        return str(text).replace(secret, "REDACTED")
    return str(text)


def _resolve_fred_api_key(api_key: str | None) -> str:
    if api_key is None:
        api_key = os.environ.get("FRED_API_KEY", "")
    return str(api_key).strip()


def _observation_start(start_date: str) -> pd.Timestamp:
    """One month before start_date so the first percent-change has a base level."""
    return (pd.Timestamp(start_date) - pd.DateOffset(months=1)).normalize()


def _realtime_year_windows(start_date: str) -> list[tuple[str, str]]:
    """
    Calendar-year realtime windows.

    A single request spanning every CPI/M2/INDPRO vintage can exceed FRED's
    vintage-date cap. One year of releases stays under that cap.
    """
    first = _observation_start(start_date)
    today = pd.Timestamp.today().normalize()
    windows: list[tuple[str, str]] = []
    for year in range(int(first.year), int(today.year) + 1):
        win_start = pd.Timestamp(year=year, month=1, day=1)
        win_end = pd.Timestamp(year=year, month=12, day=31)
        if year == int(first.year):
            win_start = max(win_start, first)
        if year == int(today.year):
            win_end = min(win_end, today)
        if win_start <= win_end:
            windows.append((win_start.strftime("%Y-%m-%d"), win_end.strftime("%Y-%m-%d")))
    return windows


def vintage_query_params(
    observation_start: str,
    realtime_start: str,
    realtime_end: str,
    offset: int = 0,
) -> dict:
    """FRED series/observations query. The API key is added by the caller, not here."""
    return {
        "observation_start": observation_start,
        "realtime_start": realtime_start,
        "realtime_end": realtime_end,
        "output_type": 1,
        "units": "lin",
        "sort_order": "asc",
        "limit": 100000,
        "offset": int(offset),
    }


def _parse_vintage_observations(observations: list, series_id: str) -> pd.DataFrame:
    """Rows from one FRED observations payload. Missing values ('.') are dropped."""
    rows: list[dict] = []
    for obs in observations:
        value = pd.to_numeric(obs.get("value"), errors="coerce")
        if pd.isna(value):
            continue
        realtime_end = str(obs.get("realtime_end") or "").strip()
        rows.append(
            {
                "series_id": str(series_id).strip().upper(),
                "date": obs.get("date"),
                "realtime_start": obs.get("realtime_start"),
                "realtime_end": realtime_end,
                "value": float(value),
            }
        )
    frame = pd.DataFrame(rows, columns=VINTAGE_COLUMNS)
    if frame.empty:
        return frame
    return _normalize_vintage_frame(frame)


def _normalize_vintage_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or len(frame) == 0:
        return _empty_vintage_frame()
    out = frame.copy()
    rename = {}
    if "observation_date" in out.columns and "date" not in out.columns:
        rename["observation_date"] = "date"
    if "series" in out.columns and "series_id" not in out.columns:
        rename["series"] = "series_id"
    if rename:
        out = out.rename(columns=rename)
    for col in VINTAGE_COLUMNS:
        if col not in out.columns:
            out[col] = pd.NA
    out = out[VINTAGE_COLUMNS]
    out["series_id"] = out["series_id"].astype(str).str.strip().str.upper()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out["realtime_start"] = pd.to_datetime(out["realtime_start"], errors="coerce")
    # FRED uses 9999-12-31 for the open-ended realtime_end. That is outside
    # pandas' timestamp range, so keep it as text. Selection uses realtime_start.
    realtime_end = out["realtime_end"].astype(str).str.strip()
    out["realtime_end"] = realtime_end.replace({"NaT": "", "None": "", "nan": ""})
    out["value"] = pd.to_numeric(out["value"], errors="coerce")
    out = out.dropna(subset=["series_id", "date", "realtime_start", "value"])
    out = out[out["series_id"].isin(_vintage_series_ids())]
    out = out.drop_duplicates(
        subset=["series_id", "date", "realtime_start", "value"],
        keep="last",
    )
    return out.sort_values(["series_id", "date", "realtime_start"]).reset_index(drop=True)


def _filter_vintage_start(frame: pd.DataFrame, start_date: str | None) -> pd.DataFrame:
    if frame.empty or not start_date:
        return frame
    cutoff = _observation_start(start_date)
    return frame.loc[frame["date"] >= cutoff].reset_index(drop=True)


def load_macro_vintages(
    cache_path: str | os.PathLike | None = None,
    start_date: str | None = None,
) -> pd.DataFrame:
    """Read data/macro_vintages.csv. Missing file → empty frame (no network)."""
    path = os.fspath(cache_path) if cache_path is not None else MACRO_VINTAGES_CACHE_PATH
    if not os.path.exists(path):
        return _empty_vintage_frame()
    try:
        raw = pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: Could not read ALFRED vintage cache {path}: {exc}")
        return _empty_vintage_frame()
    return _filter_vintage_start(_normalize_vintage_frame(raw), start_date)


def _save_macro_vintages(frame: pd.DataFrame, cache_path: str | os.PathLike) -> None:
    path = os.fspath(cache_path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    out = frame.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    out["realtime_start"] = pd.to_datetime(out["realtime_start"]).dt.strftime("%Y-%m-%d")
    out["realtime_end"] = out["realtime_end"].astype(str)
    out[VINTAGE_COLUMNS].to_csv(path, index=False)


def _fred_http_error_detail(exc: HTTPError) -> str:
    try:
        body = exc.read().decode("utf-8", errors="replace")
        payload = json.loads(body)
        message = payload.get("error_message")
        if message:
            return str(message)
    except Exception:  # noqa: BLE001
        return "request failed"
    return "request failed"


def _fred_observations_page(series_id: str, api_key: str, params: dict) -> dict:
    query = urlencode({"series_id": series_id, "api_key": api_key, "file_type": "json", **params})
    url = f"{FRED_SERIES_OBSERVATIONS_URL}?{query}"
    try:
        raw = _http_get(url)
    except HTTPError as exc:
        detail = _redact_secret(_fred_http_error_detail(exc), api_key)
        raise RuntimeError(f"{series_id} HTTP {getattr(exc, 'code', '')}: {detail}") from None
    except Exception as exc:  # noqa: BLE001
        text = _redact_secret(str(exc), api_key)
        raise RuntimeError(f"{series_id}: {text}") from None
    try:
        payload = json.loads(raw.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"{series_id}: invalid JSON ({exc})") from None
    if payload.get("error_message"):
        raise RuntimeError(f"{series_id}: {payload['error_message']}")
    return payload


def _download_series_vintages(series_id: str, api_key: str, start_date: str) -> pd.DataFrame:
    obs_start = _observation_start(start_date).strftime("%Y-%m-%d")
    frames: list[pd.DataFrame] = []
    for realtime_start, realtime_end in _realtime_year_windows(start_date):
        offset = 0
        while True:
            params = vintage_query_params(obs_start, realtime_start, realtime_end, offset=offset)
            payload = _fred_observations_page(series_id, api_key, params)
            frames.append(_parse_vintage_observations(payload.get("observations") or [], series_id))
            observations = payload.get("observations") or []
            count = int(payload.get("count") or 0)
            offset += len(observations)
            if not observations or offset >= count:
                break
    if not frames:
        return _empty_vintage_frame()
    return _normalize_vintage_frame(pd.concat(frames, ignore_index=True))


def _download_macro_vintages(api_key: str, start_date: str) -> pd.DataFrame:
    frames = []
    for series_id in _vintage_series_ids():
        print(f"  • ALFRED vintages {series_id} (realtime_start/realtime_end)...")
        frames.append(_download_series_vintages(series_id, api_key, start_date))
    if not frames:
        return _empty_vintage_frame()
    return _normalize_vintage_frame(pd.concat(frames, ignore_index=True))


def macro_vintage_source(frame: pd.DataFrame | None) -> str:
    """`alfred_live`, `alfred_cache`, or `revised_fallback` from `fetch_macro_vintages`.

    The label is stored on `frame.attrs["macro_vintage_source"]`. An empty or
    untagged frame is `revised_fallback`: the caller would be copying revised
    FRED values. A non-empty frame without the attribute is treated as a cache.
    """
    if frame is not None:
        tagged = frame.attrs.get("macro_vintage_source")
        if tagged in MACRO_VINTAGE_SOURCES:
            return str(tagged)
    if frame is None or len(frame) == 0:
        return MACRO_VINTAGE_SOURCE_REVISED
    return MACRO_VINTAGE_SOURCE_CACHE


def _tag_macro_vintage_source(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    if source not in MACRO_VINTAGE_SOURCES:
        raise ValueError(
            f"macro vintage source must be one of {sorted(MACRO_VINTAGE_SOURCES)}"
        )
    frame.attrs["macro_vintage_source"] = source
    return frame


def _source_for_vintage_frame(frame: pd.DataFrame, *, downloaded: bool) -> str:
    if frame is None or frame.empty:
        return MACRO_VINTAGE_SOURCE_REVISED
    if downloaded:
        return MACRO_VINTAGE_SOURCE_LIVE
    return MACRO_VINTAGE_SOURCE_CACHE


def _warn_vintage_fallback(path: str, reason: str, cached: pd.DataFrame) -> None:
    if cached.empty:
        print(
            f"WARNING: {reason}. ALFRED vintage download was skipped and {path} "
            "is missing or empty. CPIAUCSL, M2SL, and INDPRO would use revised "
            "FRED values, so a revision published later stays visible. "
            "HOLD_OUT and FULL walk-forwards exit unless --allow-revised-macro "
            "is passed. Set FRED_API_KEY to cache first-release and revised prints."
        )
        return
    print(
        f"WARNING: {reason}. Using cached ALFRED vintages at {path} "
        f"({len(cached)} rows) instead of a fresh download."
    )


def fetch_macro_vintages(
    start_date: str = "1996-01-01",
    *,
    cache_path: str | os.PathLike | None = None,
    api_key: str | None = None,
) -> pd.DataFrame:
    """
    Download ALFRED vintages for CPIAUCSL, M2SL, and INDPRO.

    Calls the FRED series/observations API with realtime_start/realtime_end
    (output_type=1) so each row is one published print, not today's revised
    level. The first release is the print with the earliest realtime_start;
    later rows are revisions. macro_asof keeps only prints whose realtime_start
    is on or before the decision date.

    The key is read from the environment variable FRED_API_KEY unless `api_key`
    is passed. It is never written to the cache or included in error text.
    Successful downloads replace data/macro_vintages.csv.

    If the key is absent or the download fails, return the on-disk cache when
    it exists; otherwise return an empty frame and print a warning.

    The returned frame's `attrs["macro_vintage_source"]` is `alfred_live` after
    a non-empty download, `alfred_cache` when a non-empty cache is used, or
    `revised_fallback` when the caller would have to use revised FRED values.
    `macro_asof` still warns on an empty frame for other callers.
    """
    path = os.fspath(cache_path) if cache_path is not None else MACRO_VINTAGES_CACHE_PATH
    key = _resolve_fred_api_key(api_key)
    if not key:
        cached = load_macro_vintages(path, start_date=start_date)
        _warn_vintage_fallback(path, "FRED_API_KEY is not set", cached)
        return _tag_macro_vintage_source(
            cached, _source_for_vintage_frame(cached, downloaded=False)
        )

    print("📥 Fetching ALFRED vintages for CPIAUCSL, M2SL, INDPRO...")
    try:
        frame = _download_macro_vintages(key, start_date)
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: ALFRED vintage download failed ({_redact_secret(exc, key)}).")
        cached = load_macro_vintages(path, start_date=start_date)
        _warn_vintage_fallback(path, "ALFRED vintage download failed", cached)
        return _tag_macro_vintage_source(
            cached, _source_for_vintage_frame(cached, downloaded=False)
        )

    if frame.empty:
        cached = load_macro_vintages(path, start_date=start_date)
        _warn_vintage_fallback(path, "ALFRED returned no vintage observations", cached)
        return _tag_macro_vintage_source(
            cached, _source_for_vintage_frame(cached, downloaded=False)
        )

    _save_macro_vintages(frame, path)
    print(
        f"  • Wrote ALFRED vintage cache → {path} ({len(frame)} prints, "
        f"{frame['date'].min().date()} to {frame['date'].max().date()})"
    )
    returned = _filter_vintage_start(frame, start_date)
    return _tag_macro_vintage_source(
        returned, _source_for_vintage_frame(returned, downloaded=True)
    )


def fetch_all_data(tickers, start_date="1996-01-01", use_cache=True):
    """
    Main orchestration function to fetch and return all required datasets.

    use_cache is retained for callers; remote pulls refresh on-disk caches, and
    caches are used automatically when remote providers are unavailable.
    """
    _ = use_cache  # caches are always written/read as fallback; flag kept for API compat
    prices = fetch_etf_returns(tickers, start_date)
    factors = fetch_ken_french_factors(start_date)
    macro = fetch_macro_indicators(start_date)

    # Return exactly the three variables expected by main.py
    return prices, factors, macro
