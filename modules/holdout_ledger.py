"""
Append-only HOLD_OUT usage ledger for research-card pack runs.

Records each time a pack that includes HOLD_OUT is written so design
comparisons against the out-of-sample window stay countable. Never edits
or deletes earlier rows.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Optional

import config

LEDGER_COLUMNS = (
    "run_id",
    "generated_at",
    "pr_numbers",
    "knobs_changed",
    "holdout_viewed",
    "note",
)

DEFAULT_LEDGER_PATH = (
    Path(config.__file__).resolve().parent / "data" / "research_card" / "holdout_ledger.csv"
)


def assumptions_snapshot_path(ledger_path: Path, run_id: str) -> Path:
    """Per-run assumptions JSON used to diff against the previous ledger row."""
    return Path(ledger_path).resolve().parent / "holdout_assumptions" / f"{run_id}.json"


def _truthy_holdout(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    return s in {"1", "true", "yes", "y"}


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _flat_items(obj: Any, prefix: str = "") -> dict[str, str]:
    """Flatten nested dicts to dotted keys; values are stable JSON strings."""
    out: dict[str, str] = {}
    if isinstance(obj, dict):
        for key in sorted(obj.keys(), key=lambda k: str(k)):
            if str(key) == "note":
                # Prose notes are not research knobs.
                continue
            path = f"{prefix}.{key}" if prefix else str(key)
            out.update(_flat_items(obj[key], path))
        return out
    out[prefix] = json.dumps(_jsonable(obj), sort_keys=True, default=str)
    return out


def diff_assumptions(
    previous: Optional[dict[str, Any]],
    current: dict[str, Any],
) -> str:
    """
    Human-readable diff of pack assumptions vs the previous ledger row.

    Skips free-text ``note`` fields (wording churn is not a knob change).
    Returns empty string when there is no previous row or no material diff.
    """
    if not previous:
        return ""
    prev_flat = _flat_items(previous)
    curr_flat = _flat_items(current)
    keys = sorted(set(prev_flat) | set(curr_flat))
    parts: list[str] = []
    for key in keys:
        old = prev_flat.get(key)
        new = curr_flat.get(key)
        if old == new:
            continue
        if old is None:
            parts.append(f"{key}: <absent> -> {new}")
        elif new is None:
            parts.append(f"{key}: {old} -> <absent>")
        else:
            parts.append(f"{key}: {old} -> {new}")
    return "; ".join(parts)


def read_ledger_rows(ledger_path: Path) -> list[dict[str, str]]:
    path = Path(ledger_path)
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            return []
        return [dict(row) for row in reader]


def holdout_view_count(ledger_path: Path) -> int:
    return sum(1 for row in read_ledger_rows(ledger_path) if _truthy_holdout(row.get("holdout_viewed")))


def load_assumptions_for_run(ledger_path: Path, run_id: str) -> Optional[dict[str, Any]]:
    snap = assumptions_snapshot_path(ledger_path, run_id)
    if not snap.exists():
        return None
    payload = json.loads(snap.read_text())
    if isinstance(payload, dict) and "assumptions" in payload:
        assumptions = payload["assumptions"]
        return assumptions if isinstance(assumptions, dict) else None
    return payload if isinstance(payload, dict) else None


def write_assumptions_snapshot(
    ledger_path: Path,
    run_id: str,
    assumptions: dict[str, Any],
    *,
    generated_at: Optional[str] = None,
) -> Path:
    path = assumptions_snapshot_path(ledger_path, run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"run_id": run_id, "assumptions": _jsonable(assumptions)}
    if generated_at is not None:
        payload["generated_at"] = generated_at
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path


def format_pr_numbers(prs: Optional[str | list[Any]]) -> str:
    if prs is None:
        return ""
    if isinstance(prs, str):
        return ",".join(p.strip() for p in prs.split(",") if p.strip())
    return ",".join(str(p).strip() for p in prs if str(p).strip())


def append_holdout_row(
    ledger_path: Path,
    *,
    run_id: str,
    generated_at: str,
    assumptions: dict[str, Any],
    pr_numbers: Optional[str | list[Any]] = None,
    note: str = "",
    holdout_viewed: bool = True,
    previous_assumptions: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Append one HOLD_OUT view row. Never rewrites earlier rows.

    ``knobs_changed`` is the diff of ``assumptions`` against the previous
    ledger row's stored assumptions (or ``previous_assumptions`` when given).
    """
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = read_ledger_rows(path)

    prev_assumptions = previous_assumptions
    if prev_assumptions is None and rows:
        prev_run = str(rows[-1].get("run_id") or "").strip()
        if prev_run:
            prev_assumptions = load_assumptions_for_run(path, prev_run)

    knobs = diff_assumptions(prev_assumptions, assumptions)
    new_row = {
        "run_id": str(run_id),
        "generated_at": str(generated_at),
        "pr_numbers": format_pr_numbers(pr_numbers),
        "knobs_changed": knobs,
        "holdout_viewed": "true" if holdout_viewed else "false",
        "note": note or "",
    }

    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(LEDGER_COLUMNS))
        if write_header:
            writer.writeheader()
        writer.writerow(new_row)

    write_assumptions_snapshot(
        path, str(run_id), assumptions, generated_at=str(generated_at)
    )
    count = holdout_view_count(path)
    return {"row": new_row, "holdout_view_count": count}


def maybe_append_from_pack(
    card: dict[str, Any],
    periods: list[str],
    *,
    ledger_path: Optional[Path] = None,
    pr_numbers: Optional[str | list[Any]] = None,
    note: str = "",
) -> Optional[dict[str, Any]]:
    """Append a ledger row when the pack includes HOLD_OUT; else no-op."""
    period_ids = {str(p).strip().upper() for p in periods if str(p).strip()}
    if "HOLD_OUT" not in period_ids:
        return None
    path = Path(ledger_path) if ledger_path is not None else DEFAULT_LEDGER_PATH
    assumptions = card.get("assumptions") or {}
    if not isinstance(assumptions, dict):
        assumptions = {}
    return append_holdout_row(
        path,
        run_id=str(card.get("run_id") or ""),
        generated_at=str(card.get("generated_at") or ""),
        assumptions=assumptions,
        pr_numbers=pr_numbers,
        note=note,
        holdout_viewed=True,
    )
