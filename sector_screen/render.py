"""Markdown and CSV output for one screen result."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from sector_screen import universe
from sector_screen.screen import FLAG_RULES, REGIME_RULES, MacroMetrics, RatioMetrics, ScreenResult

MISSING_TEXT = "missing"

CSV_COLUMNS = [
    "asof",
    "last_session",
    "rank",
    "ticker",
    "sector",
    "group",
    "close",
    "ret_1w",
    "ret_4w",
    "ret_12w",
    "rs_1w",
    "rs_4w",
    "rs_12w",
    "rs_4w_prev_week",
    "rank_1w",
    "rank_4w",
    "rank_12w",
    "composite_score",
    "pct_above_50dma",
    "pct_above_200dma",
    "regime",
    "flag",
    "flag_reason",
]


def _date(value: pd.Timestamp | None) -> str:
    return MISSING_TEXT if value is None else pd.Timestamp(value).date().isoformat()


def _pct(value, digits: int = 1) -> str:
    if value is None or pd.isna(value):
        return MISSING_TEXT
    # Adding 0.0 turns a rounded -0.0 into +0.0.
    return f"{round(float(value) * 100, digits) + 0.0:+.{digits}f}%"


def _num(value, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return MISSING_TEXT
    return f"{float(value):.{digits}f}"


def _bp(value) -> str:
    if value is None or pd.isna(value):
        return MISSING_TEXT
    return f"{round(float(value)) + 0.0:+.0f} bp"


def _int(value) -> str:
    if value is None or pd.isna(value):
        return "-"
    return str(int(value))


def _md_table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return lines


def _flag_lines(result: ScreenResult) -> list[str]:
    flagged = result.sectors.loc[result.sectors["flag"] != ""]
    if flagged.empty:
        return ["- Flags: none this week."]
    lines = ["- Flags:"]
    for _, row in flagged.iterrows():
        lines.append(f"  - {row['ticker']} ({row['sector']}) {row['flag']}: {row['flag_reason']}")
    return lines


def _ratio_row(metrics: RatioMetrics) -> list[str]:
    return [
        metrics.name,
        metrics.definition,
        _num(metrics.level, 4),
        *[_pct(metrics.changes.get(w), 2) for w in universe.WINDOWS_WEEKS],
    ]


def _macro_row(m: MacroMetrics) -> list[str]:
    fmt = _bp if m.change_unit == "bp" else (lambda v: _pct(v, 2))
    if m.status != "ok":
        return [m.label, m.series_id, MISSING_TEXT, MISSING_TEXT, MISSING_TEXT, MISSING_TEXT, MISSING_TEXT, m.source]
    return [
        m.label,
        m.series_id,
        _date(m.obs_date),
        _num(m.level, 2),
        *[fmt(m.changes.get(w)) for w in universe.WINDOWS_WEEKS],
        m.source,
    ]


def _data_gaps(result: ScreenResult) -> list[str]:
    gaps = []
    missing_prices = sorted(t for t, s in result.price_sources.items() if s == "missing")
    if missing_prices:
        gaps.append("prices missing for " + ", ".join(missing_prices))
    cached_prices = sorted(t for t, s in result.price_sources.items() if s == "cache")
    if cached_prices:
        gaps.append("prices from local cache for " + ", ".join(cached_prices))
    for m in result.macro:
        if m.status != "ok":
            gaps.append(f"{m.series_id} missing")
        elif m.source == "cache":
            gaps.append(f"{m.series_id} from local cache")
    for metrics in (result.def_cyc, result.breadth, result.copper_gold):
        if metrics.status != "ok":
            gaps.append(f"{metrics.definition} missing")
    gaps.append("ISM new orders missing")
    gaps.append("% holdings above 50/200 DMA blank")
    return gaps


def build_markdown(result: ScreenResult) -> str:
    regime = result.regime
    asof = _date(result.asof)
    lines = [
        f"# Sector screen: week ending {asof}",
        "",
        "## Summary",
        "",
        f"- As of: {asof} (last session used: {_date(result.last_session)}; no data after the as-of date).",
        (
            f"- Regime: **{regime.label}** (trend score {_int(regime.trend_score)}, "
            f"momentum score {_int(regime.momentum_score)}; rules below)."
        ),
        *_flag_lines(result),
        "- Data gaps: " + "; ".join(_data_gaps(result)) + ".",
        "",
        "## Sector ranking (relative strength vs SPY)",
        "",
        "Rank is the order of the mean of the 1w, 4w, and 12w RS ranks (1 = strongest); "
        "ties break on 12w RS.",
        "",
    ]
    rows = []
    for _, r in result.sectors.iterrows():
        rows.append(
            [
                _int(r["rank"]),
                r["ticker"],
                r["sector"],
                _pct(r["rs_1w"]),
                _pct(r["rs_4w"]),
                _pct(r["rs_12w"]),
                f"{_int(r['rank_1w'])}/{_int(r['rank_4w'])}/{_int(r['rank_12w'])}",
                _pct(r["rs_4w_prev_week"]),
                r["flag"] or "",
            ]
        )
    lines += _md_table(
        ["Rank", "Ticker", "Sector", "RS 1w", "RS 4w", "RS 12w", "Rank 1w/4w/12w", "RS 4w a week ago", "Flag"],
        rows,
    )
    lines += [
        "",
        "## Ratios",
        "",
        "Changes are ratio(t) / ratio(t - n weeks) - 1.",
        "",
    ]
    lines += _md_table(
        ["Ratio", "Definition", "Level", "1w", "4w", "12w"],
        [_ratio_row(m) for m in (result.def_cyc, result.breadth, result.copper_gold)],
    )
    lines += [
        "",
        "## Breadth",
        "",
        "- RSP/SPY is in the ratio table above.",
        f"- {universe.HOLDINGS_BREADTH_NOTE}",
        "",
        "## Macro (FRED)",
        "",
        "Rates and spreads change in basis points; the dollar index in percent. "
        "Only prints dated on or before the as-of date minus each series' "
        "publication lag are used.",
        "",
    ]
    lines += _md_table(
        ["Series", "FRED id", "Obs date", "Level", "1w", "4w", "12w", "Source"],
        [_macro_row(m) for m in result.macro],
    )
    lines += [
        "",
        f"- {universe.ISM_NEW_ORDERS_NOTE}",
        "",
        "## Regime",
        "",
    ]
    vote_rows = []
    for v in regime.votes:
        value = _bp(v.value) if v.signal == "HY OAS" else _pct(v.value, 2)
        vote_rows.append([f"{v.weeks}w", v.signal, value, MISSING_TEXT if v.vote is None else f"{v.vote:+d}"])
    lines += _md_table(["Axis", "Input", "Change", "Vote"], vote_rows)
    lines += ["", "```text", REGIME_RULES, "```", "", "## Flag rules", "", "```text", FLAG_RULES, "```", ""]
    if result.notes:
        lines += ["## Notes", ""] + [f"- {n}" for n in result.notes] + [""]
    return "\n".join(lines)


def build_csv_frame(result: ScreenResult) -> pd.DataFrame:
    frame = result.sectors.copy()
    frame["asof"] = _date(result.asof)
    frame["last_session"] = None if result.last_session is None else _date(result.last_session)
    frame["pct_above_50dma"] = float("nan")
    frame["pct_above_200dma"] = float("nan")
    frame["regime"] = result.regime.label
    for column in ("rank", "rank_1w", "rank_4w", "rank_12w"):
        frame[column] = frame[column].astype("Int64")
    return frame[CSV_COLUMNS]


def write_outputs(result: ScreenResult, out_dir: Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = _date(result.asof)
    md_path = out / f"{stem}.md"
    csv_path = out / f"{stem}.csv"
    md_path.write_text(build_markdown(result), encoding="utf-8")
    build_csv_frame(result).to_csv(csv_path, index=False, float_format="%.6f")
    return md_path, csv_path
