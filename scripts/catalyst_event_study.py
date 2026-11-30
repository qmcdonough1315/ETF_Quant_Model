#!/usr/bin/env python3
"""Report-only event study of supply-shock catalysts versus VOO.

Abnormal return on a trading day is the linked ETF's close-to-close simple
return minus VOO's simple return that day. Both legs use adjusted closes.
The two series are aligned on VOO sessions. A session is omitted when either
leg is missing a positive adjusted close on that session or on the previous
VOO session, so a gap is not filled in as a one-day return. The run logs the
omission and continues.

t=0 for an anchor is the first VOO session on or after that date. A Sunday
anchor (the antimony effective date 2024-09-15) therefore lands on the next
session. A date that is already a session stays t=0. If the next print is
more than a long weekend later, that print is a hole in the panel and is
not used as t=0. days_to_catalyst counts
VOO sessions from that t=0 with the same sign as scripts/catalyst_calendar.py:
positive before the event, 0 on the event session, negative after. The
default window is +60 through -20 trading days.

Every calendar row with both an announced date and an effective date is
studied, including superseded and held versions. Cancelled rows are skipped.
Each version keeps its own dates. This script does not import the scorer,
call Supabase, or change a workflow.

  PYTHONPATH=. python scripts/catalyst_event_study.py --asof 2026-11-30 --backfill

Tests pass a synthetic adjusted-close panel and do not call yfinance.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.catalyst_calendar import (  # noqa: E402
    COLUMNS,
    DEFAULT_CSV,
    Catalyst,
    etf_universe,
    load_catalysts,
)
from scripts.credit_confirm_report import (  # noqa: E402
    _normalize_index,
    closes_from_download,
    fetch_prices,
)

# Calendar schema this study reads. load_catalysts enforces COLUMNS.
CALENDAR_COLUMNS = COLUMNS

DEFAULT_SNAPSHOT = ROOT / "data" / "supply_shock" / "catalyst_event_returns.csv"
DEFAULT_REPORT_DIR = ROOT / "data" / "supply_shock"
BENCHMARK = "VOO"
DEFAULT_PRE = 60
DEFAULT_POST = 20
# Thursday close to the following Tuesday is 5 calendar days. A longer hole
# is a missing print, not a one-day return.
MAX_SESSION_GAP_DAYS = 5
ANCHORS = ("effective", "announced")

SNAPSHOT_COLUMNS = (
    "date",
    "catalyst_id",
    "version",
    "anchor",
    "days_to_catalyst",
    "etf",
    "etf_return",
    "voo_return",
    "abnormal_return",
)
SNAPSHOT_KEY = ("date", "catalyst_id", "version", "anchor", "etf")

# Trading days until the anchor. Post-event values are negative.
BUCKETS = (
    ("31-60", 31, 60),
    ("1-30", 1, 30),
    ("0", 0, 0),
    ("-1--20", -20, -1),
)

REPORT_COLUMNS = (
    "anchor",
    "scope",
    "catalyst_id",
    "version",
    "section",
    "days_to_catalyst",
    "bucket",
    "n",
    "mean_ar",
    "mean_car",
)


def eligible_catalysts(rows: list[Catalyst]) -> list[Catalyst]:
    """Rows with both dates, except cancelled. Superseded and held stay."""
    kept: list[Catalyst] = []
    for row in rows:
        if row.status == "cancelled":
            continue
        if row.announced_date is None:
            continue
        if not row.linked_etfs:
            continue
        kept.append(row)
    return kept


def price_tickers(rows: list[Catalyst]) -> list[str]:
    """VOO plus each linked book ETF, in first-seen order."""
    book = etf_universe()
    ordered = [BENCHMARK]
    for row in rows:
        for ticker in row.linked_etfs:
            if ticker == BENCHMARK or ticker not in book:
                continue
            if ticker not in ordered:
                ordered.append(ticker)
    return ordered


def history_start(rows: list[Catalyst], pre: int) -> str:
    """Calendar start that covers `pre` trading days before the earliest anchor."""
    dates: list[date] = []
    for row in rows:
        dates.append(row.effective_date)
        if row.announced_date is not None:
            dates.append(row.announced_date)
    earliest = min(dates) if dates else date.today()
    cushion = max(pre, 0) * 2 + 21
    return (earliest - timedelta(days=cushion)).isoformat()


def _tickers_without_closes(closes: pd.DataFrame, tickers: list[str]) -> list[str]:
    if closes is None or closes.empty:
        return list(tickers)
    missing: list[str] = []
    for ticker in tickers:
        if ticker not in closes.columns or closes[ticker].dropna().empty:
            missing.append(ticker)
    return missing


def download_closes(tickers: list[str], start: str) -> pd.DataFrame:
    """Adjusted closes from fetch_prices, with one retry for tickers that did not print.

    yfinance can drop a symbol when its cache database is locked. The retry is
    a second fetch_prices call for those symbols only. A symbol that is still
    empty is left for the study to log and skip.
    """
    closes = prepare_closes(fetch_prices(tickers, start), tickers)
    missing = _tickers_without_closes(closes, tickers)
    if not missing:
        return closes
    print(f"retrying price download for {', '.join(missing)}", file=sys.stderr)
    extra = prepare_closes(fetch_prices(missing, start), missing)
    frames = [frame for frame in (closes, extra) if frame is not None and not frame.empty]
    if not frames:
        return pd.DataFrame()
    merged = pd.concat(frames, axis=1)
    merged = merged.loc[:, ~merged.columns.duplicated(keep="last")]
    return merged.sort_index()


def prepare_closes(raw: pd.DataFrame | None, tickers: list[str] | None = None) -> pd.DataFrame:
    """Adjusted-close panel. A yfinance frame goes through closes_from_download."""
    if raw is None or len(raw) == 0:
        return pd.DataFrame()
    names = [str(ticker).upper() for ticker in tickers] if tickers else []
    if isinstance(raw.columns, pd.MultiIndex):
        return closes_from_download(raw, names)
    frame = raw.copy()
    date_col = next((col for col in frame.columns if str(col).lower() == "date"), None)
    if date_col is not None:
        frame = frame.set_index(date_col)
    frame.index = _normalize_index(frame.index)
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    frame.columns = [str(column).upper() for column in frame.columns]
    for column in frame.columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def _price_at(series: pd.Series, ts: pd.Timestamp) -> float | None:
    if ts not in series.index:
        return None
    value = series.loc[ts]
    if isinstance(value, pd.Series):
        value = value.iloc[-1]
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(number) or number <= 0:
        return None
    return number


def _voo_sessions(closes: pd.DataFrame) -> list[pd.Timestamp]:
    if BENCHMARK not in closes.columns:
        return []
    series = closes[BENCHMARK]
    sessions: list[pd.Timestamp] = []
    for ts in series.index:
        if _price_at(series, pd.Timestamp(ts)) is not None:
            sessions.append(pd.Timestamp(ts))
    return sessions


def _event_calendar(sessions: list[pd.Timestamp], until: pd.Timestamp) -> pd.DatetimeIndex:
    """VOO sessions, plus weekdays after the last print so a future anchor has a t=0.

    Weekdays stand in only past the last VOO print. Inside the print history the
    calendar is the sessions themselves, so a holiday VOO did not trade is not
    a session.
    """
    base = pd.DatetimeIndex(sessions)
    until = pd.Timestamp(until).normalize()
    if len(base) == 0:
        return base
    if until <= base[-1]:
        return base
    extra = pd.bdate_range(base[-1] + pd.Timedelta(days=1), until)
    if len(extra) == 0:
        return base
    return base.append(pd.DatetimeIndex(extra)).unique().sort_values()


def _anchor_pairs(row: Catalyst, anchors: tuple[str, ...]) -> list[tuple[str, date]]:
    pairs: list[tuple[str, date]] = []
    for name in anchors:
        if name == "effective":
            pairs.append((name, row.effective_date))
        elif name == "announced" and row.announced_date is not None:
            pairs.append((name, row.announced_date))
    return pairs


def _empty_snapshot() -> pd.DataFrame:
    return pd.DataFrame(columns=list(SNAPSHOT_COLUMNS))


def event_return_rows(
    rows: list[Catalyst],
    closes: pd.DataFrame,
    asof: date,
    *,
    pre: int = DEFAULT_PRE,
    post: int = DEFAULT_POST,
    anchors: tuple[str, ...] = ANCHORS,
    backfill: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Daily abnormal returns for sessions on or before `asof` inside the window.

    With backfill, every eligible catalyst contributes its elapsed window.
    Without it, a catalyst is written only when `asof` falls inside the window.
    """
    if pre < 0 or post < 0:
        raise ValueError("pre and post must be non-negative trading-day counts")
    notes: list[str] = []
    panel = prepare_closes(closes)
    sessions = _voo_sessions(panel)
    if len(sessions) < 2:
        notes.append("omitted event study: fewer than two VOO sessions with an adjusted close")
        return _empty_snapshot(), notes

    study = eligible_catalysts(rows)
    selected: list[tuple[Catalyst, str, date]] = []
    for row in study:
        selected.extend((row, name, day) for name, day in _anchor_pairs(row, anchors))
    if not selected:
        return _empty_snapshot(), notes

    asof_ts = pd.Timestamp(asof)
    until = max(pd.Timestamp(day) for _row, _name, day in selected) + pd.Timedelta(days=14)
    until = max(until, sessions[-1])
    calendar = _event_calendar(sessions, until)
    position = {pd.Timestamp(ts): index for index, ts in enumerate(calendar)}

    on_or_before = [ts for ts in calendar if ts <= asof_ts]
    asof_pos = position[on_or_before[-1]] if on_or_before else None

    def window_contains_asof(t0_pos: int) -> bool:
        if asof_pos is None:
            return False
        days_to = t0_pos - asof_pos
        return -post <= days_to <= pre

    logged_missing: set[tuple[str, str]] = set()
    logged_gaps: set[str] = set()
    logged_columns: set[str] = set()
    records: list[dict[str, object]] = []
    voo = panel[BENCHMARK]

    for row, anchor, anchor_day in selected:
        later = calendar[calendar >= pd.Timestamp(anchor_day)]
        if len(later) == 0:
            notes.append(
                f"omitted {row.catalyst_id} v{row.version} {anchor}: "
                f"no session on or after {anchor_day.isoformat()}"
            )
            continue
        t0 = pd.Timestamp(later[0])
        # A Sunday lands on Monday. A first print months later is a hole in the
        # panel, not the event session, so it does not become t=0.
        gap_to_anchor = (t0.normalize() - pd.Timestamp(anchor_day)).days
        if gap_to_anchor > MAX_SESSION_GAP_DAYS:
            notes.append(
                f"omitted {row.catalyst_id} v{row.version} {anchor}: "
                f"next session {t0.date().isoformat()} is {gap_to_anchor} calendar days "
                f"after {anchor_day.isoformat()}"
            )
            continue
        t0_pos = position[t0]
        if not backfill and not window_contains_asof(t0_pos):
            continue
        for etf in row.linked_etfs:
            if etf not in panel.columns or panel[etf].dropna().empty:
                if etf not in logged_columns:
                    logged_columns.add(etf)
                    notes.append(f"omitted {etf}: no adjusted close in the price panel")
                continue
            series = panel[etf]
            for index in range(1, len(sessions)):
                day = sessions[index]
                if day > asof_ts:
                    break
                if day not in position:
                    continue
                days_to = t0_pos - position[day]
                if days_to > pre or days_to < -post:
                    continue
                prev = sessions[index - 1]
                gap_days = (day.normalize() - prev.normalize()).days
                day_text = day.date().isoformat()
                if gap_days > MAX_SESSION_GAP_DAYS:
                    if day_text not in logged_gaps:
                        logged_gaps.add(day_text)
                        notes.append(
                            f"omitted {day_text}: previous VOO session "
                            f"{prev.date().isoformat()} is {gap_days} calendar days earlier"
                        )
                    continue
                etf_prev = _price_at(series, prev)
                etf_cur = _price_at(series, day)
                voo_prev = _price_at(voo, prev)
                voo_cur = _price_at(voo, day)
                if etf_prev is None or etf_cur is None or voo_prev is None or voo_cur is None:
                    key = (etf, day_text)
                    if key not in logged_missing:
                        logged_missing.add(key)
                        missing_on = "that session" if etf_cur is None else "the previous session"
                        notes.append(
                            f"omitted {etf} {day_text}: adjusted close missing on "
                            f"{missing_on} while VOO traded"
                        )
                    continue
                etf_return = etf_cur / etf_prev - 1.0
                voo_return = voo_cur / voo_prev - 1.0
                records.append(
                    {
                        "date": day_text,
                        "catalyst_id": row.catalyst_id,
                        "version": int(row.version),
                        "anchor": anchor,
                        "days_to_catalyst": int(days_to),
                        "etf": etf,
                        "etf_return": etf_return,
                        "voo_return": voo_return,
                        "abnormal_return": etf_return - voo_return,
                    }
                )

    frame = pd.DataFrame.from_records(records, columns=list(SNAPSHOT_COLUMNS))
    if frame.empty:
        return _empty_snapshot(), notes
    return frame.sort_values(list(SNAPSHOT_KEY)).reset_index(drop=True), notes


def _normalize_snapshot(frame: pd.DataFrame | None) -> pd.DataFrame:
    if frame is None or len(frame) == 0:
        return _empty_snapshot()
    out = frame.copy()
    for column in SNAPSHOT_COLUMNS:
        if column not in out.columns:
            out[column] = pd.NA
    out = out.loc[:, list(SNAPSHOT_COLUMNS)]
    out["date"] = out["date"].map(lambda value: pd.Timestamp(value).date().isoformat())
    out["catalyst_id"] = out["catalyst_id"].astype(str).str.strip()
    out["version"] = out["version"].map(lambda value: int(value))
    out["anchor"] = out["anchor"].astype(str).str.strip()
    out["days_to_catalyst"] = out["days_to_catalyst"].map(lambda value: int(value))
    out["etf"] = out["etf"].astype(str).str.strip().str.upper()
    for column in ("etf_return", "voo_return", "abnormal_return"):
        out[column] = out[column].map(lambda value: float(value))
    out = out.drop_duplicates(list(SNAPSHOT_KEY), keep="last")
    return out.sort_values(list(SNAPSHOT_KEY)).reset_index(drop=True)


def upsert_snapshot(path: Path, rows: pd.DataFrame) -> pd.DataFrame:
    """Insert rows, replacing any existing (date, catalyst_id, version, anchor, etf)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = _normalize_snapshot(rows)
    if path.is_file() and path.stat().st_size > 0:
        existing = _normalize_snapshot(pd.read_csv(path))
    else:
        existing = _empty_snapshot()
    if existing.empty:
        combined = fresh
    elif fresh.empty:
        combined = existing
    else:
        prior = existing.set_index(list(SNAPSHOT_KEY))
        incoming = fresh.set_index(list(SNAPSHOT_KEY))
        incoming = incoming[~incoming.index.duplicated(keep="last")]
        prior = prior[~prior.index.isin(incoming.index)]
        combined = pd.concat([prior, incoming], axis=0).reset_index()
        combined = _normalize_snapshot(combined)
    combined.to_csv(path, index=False, float_format="%.10f")
    return combined


def _with_car(rows: pd.DataFrame) -> pd.DataFrame:
    """CAR is the running sum of observed abnormal returns in calendar order.

    A session with no print is left out. It is not entered as zero, so the
    next CAR continues from the last session that did print.
    """
    if rows.empty:
        out = rows.copy()
        out["car"] = pd.Series(dtype="float64")
        return out
    parts: list[pd.DataFrame] = []
    grouped = rows.groupby(["catalyst_id", "version", "anchor", "etf"], sort=False)
    for _key, group in grouped:
        ordered = group.sort_values(["date"]).copy()
        ordered["car"] = ordered["abnormal_return"].astype(float).cumsum()
        parts.append(ordered)
    return pd.concat(parts, ignore_index=True)


def _bucket_for(days_to: int) -> str | None:
    for name, low, high in BUCKETS:
        if low <= days_to <= high:
            return name
    if days_to > 60:
        return ">60"
    if days_to < -20:
        return "<-20"
    return None


def _bucket_order(names: list[str]) -> list[str]:
    preferred = [">60", *[name for name, _low, _high in BUCKETS], "<-20"]
    return [name for name in preferred if name in names]


def _blank_record(
    anchor: str,
    scope: str,
    catalyst_id: str,
    version: str,
    section: str,
    *,
    days_to: str = "",
    bucket: str = "",
    n: int = 0,
    mean_ar: float | None = None,
    mean_car: float | None = None,
) -> dict[str, object]:
    return {
        "anchor": anchor,
        "scope": scope,
        "catalyst_id": catalyst_id,
        "version": version,
        "section": section,
        "days_to_catalyst": days_to,
        "bucket": bucket,
        "n": n,
        "mean_ar": mean_ar,
        "mean_car": mean_car,
    }


def _path_records(frame: pd.DataFrame, anchor: str, scope: str, catalyst_id: str, version: str) -> list[dict]:
    if frame.empty:
        return []
    records: list[dict] = []
    grouped = frame.groupby("days_to_catalyst", sort=False)
    for days_to, group in grouped:
        records.append(
            _blank_record(
                anchor,
                scope,
                catalyst_id,
                version,
                "path",
                days_to=str(int(days_to)),
                n=int(len(group)),
                mean_ar=float(group["abnormal_return"].mean()),
                mean_car=float(group["car"].mean()),
            )
        )
    records.sort(key=lambda item: int(item["days_to_catalyst"]), reverse=True)
    return records


def _bucket_records(
    frame: pd.DataFrame,
    anchor: str,
    scope: str,
    catalyst_id: str,
    version: str,
) -> list[dict]:
    counts: dict[str, list[float]] = {name: [] for name, _low, _high in BUCKETS}
    if not frame.empty:
        for days_to, abnormal in zip(frame["days_to_catalyst"], frame["abnormal_return"], strict=True):
            name = _bucket_for(int(days_to))
            if name is None:
                continue
            counts.setdefault(name, []).append(float(abnormal))
    records: list[dict] = []
    for name in _bucket_order(list(counts)):
        values = counts.get(name, [])
        mean_ar = sum(values) / len(values) if values else None
        records.append(
            _blank_record(
                anchor,
                scope,
                catalyst_id,
                version,
                "bucket",
                bucket=name,
                n=len(values),
                mean_ar=mean_ar,
            )
        )
    return records


def summarize_returns(
    rows: pd.DataFrame,
    anchors: tuple[str, ...] = ANCHORS,
) -> pd.DataFrame:
    """Mean AR and mean CAR by event time, plus the bucket mean AR.

    Each linked ETF is its own path. Means weight each observed ETF-day
    equally. A missing session is omitted from the mean.
    """
    frame = _with_car(rows) if rows is not None and len(rows) else _empty_snapshot()
    if "car" not in frame.columns:
        frame = _with_car(frame)
    records: list[dict] = []
    present_anchors = [name for name in anchors if name in ANCHORS]
    if frame.empty:
        groups: list[tuple[str, pd.DataFrame]] = []
    else:
        groups = []
        for anchor in present_anchors:
            subset = frame[frame["anchor"] == anchor]
            if subset.empty:
                continue
            groups.append((anchor, subset))

    for anchor in present_anchors:
        subset = next((part for name, part in groups if name == anchor), frame.iloc[0:0])
        records.extend(_path_records(subset, anchor, "overall", "", ""))
        records.extend(_bucket_records(subset, anchor, "overall", "", ""))
        if subset.empty:
            continue
        keys = (
            subset[["catalyst_id", "version"]]
            .drop_duplicates()
            .sort_values(["catalyst_id", "version"])
        )
        for catalyst_id, version in keys.itertuples(index=False):
            part = subset[
                (subset["catalyst_id"] == catalyst_id) & (subset["version"] == version)
            ]
            ident = str(catalyst_id)
            ver = str(int(version))
            records.extend(_path_records(part, anchor, "catalyst", ident, ver))
            records.extend(_bucket_records(part, anchor, "catalyst", ident, ver))
    if not records:
        for anchor in present_anchors:
            records.extend(_bucket_records(frame.iloc[0:0], anchor, "overall", "", ""))
    return pd.DataFrame.from_records(records, columns=list(REPORT_COLUMNS))


def _cell(value: object, *, digits: int | None = None) -> str:
    if value is None or value == "":
        return ""
    try:
        missing = bool(pd.isna(value))
    except (TypeError, ValueError):
        missing = False
    if missing:
        return ""
    if digits is not None:
        return f"{float(value):.{digits}f}"
    return str(value)


def write_summary_csv(path: Path, summary: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [",".join(REPORT_COLUMNS)]
    records = summary.to_dict(orient="records") if len(summary) else []
    for mapping in records:
        cells: list[str] = []
        for column in REPORT_COLUMNS:
            value = mapping[column]
            if column in ("mean_ar", "mean_car"):
                cells.append(_cell(value, digits=10))
            elif column == "n":
                cells.append("0" if value is None or value == "" else str(int(value)))
            elif value is None or (isinstance(value, float) and pd.isna(value)):
                cells.append("")
            else:
                cells.append(str(value))
        lines.append(",".join(cells))
    path.write_text("\n".join(lines) + "\n")


def _markdown_table(summary: pd.DataFrame, section: str) -> str:
    view = summary[summary["section"] == section]
    if section == "path":
        header = "| days_to_catalyst | n | mean_ar | mean_car |"
        rule = "|---|---|---|---|"
        body = [
            "| {days} | {n} | {ar} | {car} |".format(
                days=row.days_to_catalyst,
                n=int(row.n),
                ar=_cell(row.mean_ar, digits=6),
                car=_cell(row.mean_car, digits=6),
            )
            for row in view.itertuples(index=False)
        ]
    else:
        header = "| bucket | n | mean_ar |"
        rule = "|---|---|---|"
        body = [
            "| {bucket} | {n} | {ar} |".format(
                bucket=row.bucket,
                n=int(row.n),
                ar=_cell(row.mean_ar, digits=6),
            )
            for row in view.itertuples(index=False)
        ]
    if not body:
        body = ["|  |  |  |" if section == "bucket" else "|  |  |  |  |"]
    return "\n".join([header, rule, *body])


def render_markdown(summary: pd.DataFrame, asof: date, pre: int, post: int) -> str:
    """Short report: mean AR/CAR path and bucket mean AR, overall and per catalyst."""
    lines = [
        f"# Catalyst event study as of {asof.isoformat()}",
        "",
        "Abnormal return is the linked ETF's close-to-close simple return minus VOO",
        "on VOO sessions where both have an adjusted close. `t=0` is the first VOO",
        "session on or after the anchor date. `days_to_catalyst` counts trading days",
        "until that session (positive before, negative after). CAR is the cumulative",
        "sum of that path's observed abnormal returns. A missing session is left out",
        "of the mean and is not filled with zero. Each linked ETF is one path.",
        "",
        f"Window: {pre} trading days before t=0 through {post} after.",
        "",
    ]
    if summary.empty:
        lines.append("No abnormal returns in this window.")
        lines.append("")
        return "\n".join(lines)

    anchors = list(dict.fromkeys(summary["anchor"].tolist()))
    for anchor in anchors:
        block = summary[summary["anchor"] == anchor]
        lines.append(f"## {anchor} anchor")
        lines.append("")
        overall = block[block["scope"] == "overall"]
        lines.append("### Overall path")
        lines.append("")
        lines.append(_markdown_table(overall, "path"))
        lines.append("")
        lines.append("### Overall buckets")
        lines.append("")
        lines.append(_markdown_table(overall, "bucket"))
        lines.append("")
        catalysts = block[block["scope"] == "catalyst"]
        if catalysts.empty:
            continue
        lines.append("### Per catalyst")
        lines.append("")
        keys = (
            catalysts[["catalyst_id", "version"]]
            .drop_duplicates()
            .itertuples(index=False)
        )
        for catalyst_id, version in keys:
            part = catalysts[
                (catalysts["catalyst_id"] == catalyst_id) & (catalysts["version"] == version)
            ]
            lines.append(f"#### {catalyst_id} v{version}")
            lines.append("")
            lines.append(_markdown_table(part, "path"))
            lines.append("")
            lines.append(_markdown_table(part, "bucket"))
            lines.append("")
    return "\n".join(lines)


def render_compact(summary: pd.DataFrame, asof: date) -> str:
    """Overall bucket table for stdout."""
    lines = [f"catalyst event study as of {asof.isoformat()}"]
    header = f"{'anchor':<12}{'bucket':<10}{'n':>6}{'mean_ar':>14}"
    lines.append(header)
    overall = summary[(summary["scope"] == "overall") & (summary["section"] == "bucket")]
    if overall.empty:
        lines.append("(no rows)")
    for row in overall.itertuples(index=False):
        lines.append(
            f"{row.anchor:<12}{row.bucket:<10}{int(row.n):>6}{_cell(row.mean_ar, digits=6):>14}"
        )
    return "\n".join(lines) + "\n"


def report_paths(report_dir: Path, asof: date) -> tuple[Path, Path]:
    stem = Path(report_dir) / f"catalyst_event_study_{asof.isoformat()}"
    return stem.with_suffix(".csv"), stem.with_suffix(".md")


def write_reports(
    report_dir: Path,
    asof: date,
    summary: pd.DataFrame,
    pre: int,
    post: int,
) -> tuple[Path, Path]:
    csv_path, md_path = report_paths(report_dir, asof)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_summary_csv(csv_path, summary)
    md_path.write_text(render_markdown(summary, asof, pre, post))
    return csv_path, md_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asof", required=True, type=date.fromisoformat)
    parser.add_argument("--pre", type=int, default=DEFAULT_PRE, help="Trading days before t=0 (default 60)")
    parser.add_argument("--post", type=int, default=DEFAULT_POST, help="Trading days after t=0 (default 20)")
    parser.add_argument("--anchor", choices=("effective", "announced", "both"), default="both")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument(
        "--backfill",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write the full elapsed window (default). --no-backfill keeps catalysts whose window contains --asof.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    if args.pre < 0 or args.post < 0:
        raise SystemExit("pre and post must be non-negative")
    anchors = ANCHORS if args.anchor == "both" else (args.anchor,)
    rows = load_catalysts(args.csv, universe=etf_universe())
    study = eligible_catalysts(rows)
    tickers = price_tickers(study)
    closes = download_closes(tickers, history_start(study, args.pre))
    fresh, notes = event_return_rows(
        study,
        closes,
        args.asof,
        pre=args.pre,
        post=args.post,
        anchors=anchors,
        backfill=args.backfill,
    )
    shown = notes[:30]
    for note in shown:
        print(note, file=sys.stderr)
    if len(notes) > len(shown):
        print(f"{len(notes) - len(shown)} further omissions not shown", file=sys.stderr)
    combined = upsert_snapshot(args.snapshot, fresh)
    summary = summarize_returns(fresh, anchors)
    csv_path, md_path = write_reports(args.report_dir, args.asof, summary, args.pre, args.post)
    sys.stdout.write(render_compact(summary, args.asof))
    sys.stdout.write(
        f"snapshot {args.snapshot} rows={len(combined)} wrote={len(fresh)}\n"
        f"report {csv_path}\n"
        f"report {md_path}\n"
    )


if __name__ == "__main__":
    main()
