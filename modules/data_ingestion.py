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
    apply_ticker_renames_to_prices,
    live_decision_asof,
)

CACHE_DIR = "data"
os.makedirs(CACHE_DIR, exist_ok=True)

FACTORS_CACHE_PATH = os.path.join(CACHE_DIR, "fama_french_factors.csv")
MACRO_CACHE_PATH = os.path.join(CACHE_DIR, "macro_indicators.csv")
MACRO_VINTAGES_CACHE_PATH = os.path.join(CACHE_DIR, "macro_vintages.csv")
BOND_FACTORS_CACHE_PATH = os.path.join(CACHE_DIR, "bond_factors.csv")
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
    # pct_change on the continuous successor series first, then split across the
    # rename month so the boundary return is not lost to NaN/NaN.
    monthly_returns = prices.dropna(how='all', axis=1).pct_change().dropna(how='all')
    monthly_returns = apply_ticker_renames_to_prices(monthly_returns)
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

        # Keep partial months: lag-2 series (CPI/M2/INDPRO) are often NaN in the
        # current and prior calendar months while market/daily series already
        # have prints. A joint dropna() hid those prints and made per-series
        # freshness checks look falsely stale (PR #82).
        out = macro_monthly.dropna(how="all")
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
        return _attach_provenance(raw.dropna(how="all"), "cache")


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


def _reject_universe_series(series_ids: list[str]) -> None:
    """Bond factors must be FRED series, never names from the ETF universe."""
    universe = {str(ticker).upper() for ticker in config.ETF_POPULATION}
    leaked = [sid for sid in series_ids if sid and str(sid).upper() in universe]
    if leaked:
        raise ValueError(
            "Bond factors are built from FRED series, not ETF_POPULATION tickers: "
            + ", ".join(leaked)
        )


def _fred_history_label(series_id: str, levels: pd.Series) -> str:
    clean = pd.to_numeric(levels, errors="coerce").dropna()
    if clean.empty:
        return f"FRED {series_id}: 0 observations"
    start = pd.Timestamp(clean.index.min())
    end = pd.Timestamp(clean.index.max())
    years = (end - start).days / 365.25
    return (
        f"FRED {series_id}: {len(clean)} observations, {years:.2f} years "
        f"({start.date()} → {end.date()})"
    )


def _download_fred_levels(series_id: str, start_date: str) -> pd.Series:
    """Daily or monthly FRED levels. One extra month so the first return has a base."""
    _reject_universe_series([series_id])
    start_dt = _observation_start(start_date).to_pydatetime()
    raw = web.DataReader(series_id, "fred", start_dt)
    if isinstance(raw, pd.Series):
        series = raw
    else:
        if series_id in raw.columns:
            series = raw[series_id]
        else:
            series = raw.iloc[:, 0]
    series = pd.to_numeric(series, errors="coerce").dropna()
    series.name = series_id
    return series.sort_index()


def _covers_start(levels: pd.Series, start_date: str) -> bool:
    """True when the first print is in or before the requested start month."""
    clean = pd.to_numeric(levels, errors="coerce").dropna()
    if clean.empty:
        return False
    first = pd.Timestamp(clean.index.min()).to_period("M")
    start = pd.Period(pd.Timestamp(start_date), freq="M")
    return first <= start


def _to_month_end_levels(levels: pd.Series) -> pd.Series:
    values = pd.to_numeric(levels, errors="coerce")
    if isinstance(values.index, pd.PeriodIndex):
        idx = values.index.to_timestamp()
    else:
        idx = pd.to_datetime(values.index)
    monthly = pd.Series(values.to_numpy(), index=idx).resample("ME").last().dropna()
    monthly.index = monthly.index.to_period("M")
    return monthly


def _monthly_index_return(levels: pd.Series) -> pd.Series:
    monthly = _to_month_end_levels(levels)
    return monthly.pct_change()


def treasury_return_from_yield(yield_pct: pd.Series, duration: float) -> pd.Series:
    """
    Approximate a long-Treasury monthly total return from an annual percent yield.

    ``r_t = y_{t-1}/12 - duration * (y_t - y_{t-1})`` with ``y`` in decimal.
    Carry is the previous yield accrued for one month. The second term is the
    duration price change. Duration 8 is about a 10-year par bond.
    """
    monthly_yield = _to_month_end_levels(yield_pct)
    y = monthly_yield.astype(float) / 100.0
    return (y.shift(1) / 12.0) - float(duration) * y.diff()


def def_return_from_baa_minus_dgs10(
    baa_pct: pd.Series,
    dgs10_pct: pd.Series,
    duration: float = 8.0,
) -> pd.Series:
    """
    Approximate DEF as ``-duration * Δ(DBAA − DGS10)`` with yields in decimal.

    ``DEF_PROXY_DURATION`` (default 8.0) is an assumption, not a calibration.
    Research alternate only; live DEF stays the ICE corporate−Treasury spread.
    """
    baa = _to_month_end_levels(baa_pct).astype(float) / 100.0
    dgs = _to_month_end_levels(dgs10_pct).astype(float) / 100.0
    baa_m, dgs_m = baa.align(dgs, join="inner")
    spread = baa_m - dgs_m
    return (-float(duration) * spread.diff()).rename("DEF_PROXY")


def _rf_monthly(rf: pd.Series) -> pd.Series:
    values = pd.to_numeric(rf, errors="coerce")
    if isinstance(values.index, pd.PeriodIndex):
        stamps = values.index.to_timestamp(how="end")
    else:
        stamps = pd.to_datetime(values.index)
    monthly = pd.Series(values.to_numpy(), index=stamps).resample("ME").last()
    monthly.index = monthly.index.to_period("M")
    return monthly.dropna()


def _tbill_monthly_return(yield_pct: pd.Series) -> pd.Series:
    """De-annualize a percent T-bill yield into a monthly decimal return."""
    monthly = _to_month_end_levels(yield_pct)
    return monthly.astype(float) / 100.0 / 12.0


def assemble_bond_factors(
    *,
    corp_levels: pd.Series,
    yield_levels: pd.Series | None,
    rf: pd.Series,
    treasury_levels: pd.Series | None = None,
    treasury_series_id: str | None = None,
    duration: float = 8.0,
    start_date: str = "1996-01-01",
    today=None,
    baa_levels: pd.Series | None = None,
    use_def_proxy: bool = False,
    def_proxy_duration: float = 8.0,
) -> pd.DataFrame:
    """
    Build monthly TERM and DEF.

    TERM is the long-Treasury total return minus RF. DEF is the corporate
    total return minus that same Treasury return (the credit spread return;
    RF cancels). An ICE BofA Treasury total-return index is used only when its
    first month is on or before ``start_date``. Otherwise TERM uses the DGS10
    duration approximation.

    When ``use_def_proxy`` is True, also build ``DEF_PROXY`` from Moody's BAA
    minus DGS10 (``-def_proxy_duration × Δ(DBAA − DGS10)``) as a labeled
    research alternate. Live ``DEF`` stays the ICE spread; ``def_source``
    records the proxy provenance.

    Dates are the month the return occurred. The unfinished current calendar
    month is dropped, the same rule as ETF monthly bars. Decision-time code
    then applies ``ken_french_asof`` (default one month) to the merged factor
    frame, so bond factors share the Ken French publication lag.
    """
    corp_return = _monthly_index_return(corp_levels)
    use_index = treasury_levels is not None and _covers_start(treasury_levels, start_date)
    if use_index:
        treasury_return = _monthly_index_return(treasury_levels)
        term_source = "ice_bofa_treasury_tr"
    else:
        if yield_levels is None:
            raise ValueError("DGS10 yields are required when no long Treasury total-return index is available")
        treasury_return = treasury_return_from_yield(yield_levels, duration)
        term_source = "dgs10_duration"

    frame = pd.concat(
        [
            treasury_return.rename("treasury_return"),
            corp_return.rename("corp_return"),
            _rf_monthly(rf).rename("RF"),
        ],
        axis=1,
    )
    frame["TERM"] = frame["treasury_return"] - frame["RF"]
    frame["DEF"] = frame["corp_return"] - frame["treasury_return"]
    ice_def_source = "ice_bofa_corp_minus_treasury"
    if use_def_proxy:
        if baa_levels is None or yield_levels is None:
            raise ValueError("DBAA and DGS10 yields are required when USE_DEF_YIELD_PROXY is on")
        frame["DEF_PROXY"] = def_return_from_baa_minus_dgs10(
            baa_levels, yield_levels, duration=def_proxy_duration
        )
        def_source = "baa_minus_dgs10_duration"
    else:
        def_source = ice_def_source
    frame = frame.dropna(subset=["TERM"]).sort_index()
    frame = _drop_unfinished_calendar_month(frame, today=today)
    start = pd.Period(pd.Timestamp(start_date), freq="M")
    frame = frame.loc[frame.index >= start].copy()
    frame["term_source"] = term_source
    frame["def_source"] = def_source
    frame.attrs["term_source"] = term_source
    frame.attrs["def_source"] = def_source
    frame.attrs["ice_def_source"] = ice_def_source
    frame.attrs["treasury_series_id"] = treasury_series_id if use_index else None
    frame.attrs["duration"] = None if use_index else float(duration)
    frame.attrs["def_proxy_duration"] = (
        float(def_proxy_duration) if use_def_proxy else None
    )
    return frame


def _bond_factor_columns(frame: pd.DataFrame) -> pd.DataFrame:
    keep = [
        c
        for c in (
            "TERM",
            "DEF",
            "DEF_PROXY",
            "treasury_return",
            "corp_return",
            "term_source",
            "def_source",
        )
        if c in frame.columns
    ]
    return frame[keep].copy()


def _save_bond_factor_cache(frame: pd.DataFrame, cache_path: str | None = None) -> None:
    path = cache_path or BOND_FACTORS_CACHE_PATH
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    cache = _bond_factor_columns(frame).copy()
    cache = cache.reset_index()
    cache = cache.rename(columns={cache.columns[0]: "Date"})
    cache["Date"] = cache["Date"].astype(str)
    cache.to_csv(path, index=False)


def _load_bond_factor_cache(start_date: str, cache_path: str | None = None) -> pd.DataFrame:
    path = cache_path or BOND_FACTORS_CACHE_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    raw = pd.read_csv(path)
    date_col = "Date" if "Date" in raw.columns else raw.columns[0]
    raw[date_col] = pd.to_datetime(raw[date_col])
    raw = raw.set_index(date_col).sort_index()
    raw.index = raw.index.to_period("M")
    start = pd.Period(pd.Timestamp(start_date), freq="M")
    out = raw.loc[raw.index >= start].copy()
    if "term_source" in out.columns and len(out):
        out.attrs["term_source"] = str(out["term_source"].iloc[-1])
    if "def_source" in out.columns and len(out):
        out.attrs["def_source"] = str(out["def_source"].iloc[-1])
    return out


def _print_bond_factor_span(frame: pd.DataFrame) -> None:
    source = frame.attrs.get("term_source") or (
        str(frame["term_source"].iloc[-1]) if "term_source" in frame.columns and len(frame) else "unknown"
    )
    print(f"  • TERM source: {source}")
    def_source = frame.attrs.get("def_source") or (
        str(frame["def_source"].iloc[-1]) if "def_source" in frame.columns and len(frame) else None
    )
    if def_source is not None:
        print(f"  • DEF source: {def_source}")
    for column in ("TERM", "DEF", "DEF_PROXY"):
        if column not in frame.columns:
            continue
        present = frame[column].dropna()
        if present.empty:
            print(f"  • {column}: 0 monthly returns")
            continue
        n = int(len(present))
        print(
            f"  • {column}: {n} monthly returns, {n / 12:.2f} years "
            f"({present.index.min()} → {present.index.max()})"
        )


def fetch_bond_factors(
    start: str = "1996-01-01",
    rf: pd.Series | None = None,
    today=None,
) -> pd.DataFrame:
    """
    Monthly TERM and DEF from FRED, not from ``ETF_POPULATION``.

    TERM = long-Treasury total return − risk-free rate.
    DEF = corporate total return − Treasury total return.

    The corporate leg is the ICE BofA US Corporate total-return index
    (``BOND_CORPORATE_TR_SERIES``, ``BAMLCC0A0CMTRIV``). FRED's ICE history is
    printed as observations and years. A Treasury total-return index is
    preferred when ``BOND_TREASURY_TR_SERIES`` is set and the download reaches
    ``start``; otherwise TERM is approximated from ``DGS10`` yield changes with
    ``BOND_TERM_DURATION`` (about 8).

    When ``USE_DEF_YIELD_PROXY`` is True, also download Moody's ``DBAA`` and
    build labeled ``DEF_PROXY`` = ``-DEF_PROXY_DURATION × Δ(DBAA − DGS10)``.
    Live ``DEF`` and the columns joined onto Ken French stay the ICE spread;
    the proxy is research-only and off by default.

    ``rf`` should be Ken French RF (monthly decimal), the same rate the Kalman
    regression subtracts from ETF returns. When it is omitted, FRED ``TB3MS``
    is de-annualized.

    Publication lag matches the other monthly inputs: the unfinished calendar
    month is dropped here, and ``ken_french_asof`` drops the decision month
    once these columns sit on the factor frame.
    """
    print("📥 Fetching bond factors (TERM, DEF) from FRED...")
    corp_id = str(config.BOND_CORPORATE_TR_SERIES)
    yield_id = str(config.BOND_TERM_YIELD_SERIES)
    treasury_id = getattr(config, "BOND_TREASURY_TR_SERIES", None)
    treasury_id = str(treasury_id).strip() if treasury_id else None
    use_def_proxy = bool(getattr(config, "USE_DEF_YIELD_PROXY", False))
    baa_id = str(getattr(config, "BOND_DEF_BAA_SERIES", "DBAA"))
    ids = [corp_id, yield_id]
    if treasury_id:
        ids.append(treasury_id)
    if use_def_proxy:
        ids.append(baa_id)
    if rf is None:
        ids.append(str(config.BOND_RF_SERIES))
    _reject_universe_series(ids)

    corp_levels = _download_fred_levels(corp_id, start)
    # The review asked for this length. ICE truncated FRED to about three years
    # in April 2026, so print the span FRED actually returned.
    print(f"  • {_fred_history_label(corp_id, corp_levels)}")

    treasury_levels = None
    if treasury_id:
        treasury_levels = _download_fred_levels(treasury_id, start)
        print(f"  • {_fred_history_label(treasury_id, treasury_levels)}")
        if _covers_start(treasury_levels, start):
            print(f"  • Using {treasury_id} for the Treasury total return (covers {start}).")
        else:
            print(
                f"  • {treasury_id} does not cover {start}. "
                f"TERM falls back to {yield_id} yield changes with duration "
                f"{float(config.BOND_TERM_DURATION):.1f}."
            )
            treasury_levels = None
    else:
        print(
            "  • No ICE BofA Treasury total-return series is configured. "
            "FRED does not publish one with history back to the model start "
            "(checked 2026-11-30). TERM uses "
            f"{yield_id} yield changes with duration {float(config.BOND_TERM_DURATION):.1f}."
        )

    yield_levels = None
    if treasury_levels is None or use_def_proxy:
        yield_levels = _download_fred_levels(yield_id, start)
        print(f"  • {_fred_history_label(yield_id, yield_levels)}")

    baa_levels = None
    if use_def_proxy:
        baa_levels = _download_fred_levels(baa_id, start)
        print(f"  • {_fred_history_label(baa_id, baa_levels)}")
        print(
            "  • USE_DEF_YIELD_PROXY is on: building labeled DEF_PROXY from "
            f"{baa_id} − {yield_id} with duration "
            f"{float(getattr(config, 'DEF_PROXY_DURATION', 8.0)):.1f} "
            "(research alternate; live DEF stays ICE)."
        )
    else:
        print(
            "  • USE_DEF_YIELD_PROXY is off (default): DEF stays ICE "
            f"{corp_id} − Treasury; no BAA−DGS10 proxy."
        )

    if rf is None:
        rf_id = str(config.BOND_RF_SERIES)
        rf_levels = _download_fred_levels(rf_id, start)
        print(f"  • RF fallback {_fred_history_label(rf_id, rf_levels)}")
        rf = _tbill_monthly_return(rf_levels)

    frame = assemble_bond_factors(
        corp_levels=corp_levels,
        yield_levels=yield_levels,
        rf=rf,
        treasury_levels=treasury_levels,
        treasury_series_id=treasury_id,
        duration=float(config.BOND_TERM_DURATION),
        start_date=start,
        today=today,
        baa_levels=baa_levels,
        use_def_proxy=use_def_proxy,
        def_proxy_duration=float(getattr(config, "DEF_PROXY_DURATION", 8.0)),
    )
    _print_bond_factor_span(frame)
    _save_bond_factor_cache(frame)
    print(f"  • Wrote bond-factor cache → {BOND_FACTORS_CACHE_PATH}")
    return _attach_provenance(frame, "live")


def _attach_bond_factors(factors: pd.DataFrame, start_date: str) -> pd.DataFrame:
    """Left-join TERM and DEF onto the Ken French frame. Failures do not drop FF."""
    bonds = None
    try:
        rf = factors["RF"] if "RF" in factors.columns else None
        bonds = fetch_bond_factors(start_date, rf=rf)
    except Exception as exc:  # noqa: BLE001 — equity factors still run
        print(f"  • Bond factor fetch failed: {exc}")
        try:
            bonds = _load_bond_factor_cache(start_date)
            print(
                f"  • Using cached bond factors through {bonds.index.max()} "
                f"({BOND_FACTORS_CACHE_PATH})"
            )
        except Exception as cache_exc:  # noqa: BLE001
            print(f"  • No bond-factor cache ({cache_exc}).")
    if bonds is None or bonds.empty or "TERM" not in bonds.columns or "DEF" not in bonds.columns:
        if bool(getattr(config, "FIXED_INCOME_FACTORS", False)):
            print(
                "WARNING: FIXED_INCOME_FACTORS is True but TERM and DEF are missing. "
                "Fixed-income names stay on the six equity factors."
            )
        return factors
    attrs = dict(factors.attrs)
    out = factors.join(bonds[["TERM", "DEF"]], how="left")
    out.attrs.update(attrs)
    return out


def fetch_all_data(tickers, start_date="1996-01-01", use_cache=True):
    """
    Main orchestration function to fetch and return all required datasets.

    use_cache is retained for callers; remote pulls refresh on-disk caches, and
    caches are used automatically when remote providers are unavailable.
    """
    _ = use_cache  # caches are always written/read as fallback; flag kept for API compat
    prices = fetch_etf_returns(tickers, start_date)
    factors = fetch_ken_french_factors(start_date)
    # TERM/DEF ride on the same frame so ken_french_asof applies the one-month
    # publication lag to bond factors and equity factors together.
    factors = _attach_bond_factors(factors, start_date)
    macro = fetch_macro_indicators(start_date)

    # Return exactly the three variables expected by main.py
    return prices, factors, macro
