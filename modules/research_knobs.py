"""Freeze the research knobs used on a tune=False walk-forward slice.

HOLD_OUT is the out-of-sample report card. A tune=False run loads
``data/research_card/locked_knobs.json`` when that file exists, refuses to
start when ``config.py`` has drifted from it, and refuses in-run updates.
``fit_research_knobs`` is the only place a walk-forward run may write those
knobs. There is no grid search today; the hook is a no-op until a tuner
passes a proposal, and a proposal is rejected when ``tune`` is False.

The committed lockfile is a snapshot of ``config.py`` as of the commit that
added it. It is not a reconstruction of the knobs that were live before
HOLD_OUT started on 2024-07-31.
"""

from __future__ import annotations

import copy
import json
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterator

import config

# Knobs a later tuner might fit on a development window. tune=False freezes
# this set for the run and records it on summary.json.
RESEARCH_KNOB_NAMES: tuple[str, ...] = (
    "ALPHA_SHRINKAGE_WEIGHT",
    "FACTOR_GBM_PARAMS",
    "KALMAN_TRANSITION_VARIANCE",
    "KALMAN_OBS_VARIANCE_MODE",
    "KALMAN_OBS_VARIANCE_FIXED",
    "KALMAN_OBS_VARIANCE_FLOOR",
    "KALMAN_SEED_MONTHS",
    "FACTOR_TILTS",
    "MAX_ASSET_WEIGHT",
    "MAX_CATEGORY_WEIGHT",
    "MIN_ASSET_WEIGHT",
    "MAX_HOLDINGS",
    "HML_CMA_TILT_INTENSITY",
    "FORECAST_HORIZON_MONTHS",
    "FUND_SCORE_EWM_TAIL_MONTHS",
    "FUND_SCORE_EWM_SPAN",
    "HORIZON_VOL_LOOKBACK_MONTHS",
    "FIXED_INCOME_FACTORS",
)

ROOT = Path(__file__).resolve().parents[1]
LOCKED_KNOBS_PATH = ROOT / "data" / "research_card" / "locked_knobs.json"

LOCK_NOTE = (
    "Starting snapshot of the research knobs in config.py. "
    "This is not a reconstruction of the knobs that were live before "
    "HOLD_OUT started on 2024-07-31. Treat this file as the lock for the "
    "out-of-sample report card as of the commit that wrote it."
)


class ResearchKnobsFrozen(RuntimeError):
    """A tune=False run tried to fit or mutate a frozen research knob."""


@dataclass(frozen=True)
class KnobFreeze:
    """What a walk-forward run is allowed to do with research knobs."""

    tune: bool
    headline_oos: bool
    frozen_knobs: dict[str, Any] | None
    apply_knobs: dict[str, Any] | None
    lock_path: Path | None
    lock_display: str | None
    lock_loaded: bool
    lock_written: bool
    knob_lock_override: bool
    knob_drift: tuple[str, ...]

    def summary_fields(self) -> dict[str, Any]:
        lock = None
        if not self.tune:
            lock = {
                "path": self.lock_display,
                "loaded": self.lock_loaded,
                "written": self.lock_written,
                "override": self.knob_lock_override,
                "drift": list(self.knob_drift),
            }
        return {
            "tune": bool(self.tune),
            "headline_oos": bool(self.headline_oos),
            "frozen_knobs": copy.deepcopy(self.frozen_knobs),
            "knob_lock": lock,
        }


def snapshot_research_knobs() -> dict[str, Any]:
    """Deep copy of the live research knobs, in lockfile order."""
    return {name: copy.deepcopy(getattr(config, name)) for name in RESEARCH_KNOB_NAMES}


def values_equal(left: Any, right: Any) -> bool:
    """Compare knob values after a JSON round-trip (1 and 1.0 match)."""
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            return False
        return all(values_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if len(left) != len(right):
            return False
        return all(values_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return float(left) == float(right)
    return left == right


def drifted_keys(left: dict[str, Any], right: dict[str, Any]) -> list[str]:
    """Research-knob names whose values differ. Missing keys count as drift."""
    drifted: list[str] = []
    for name in RESEARCH_KNOB_NAMES:
        if not values_equal(left.get(name), right.get(name)):
            drifted.append(name)
    return drifted


def display_lock_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def load_locked_knobs(path: Path | None = None) -> dict[str, Any]:
    """Return the ``knobs`` object from the lockfile."""
    lock_path = LOCKED_KNOBS_PATH if path is None else Path(path)
    try:
        payload = json.loads(lock_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise SystemExit(f"Research-knob lockfile is missing: {lock_path}") from exc
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Research-knob lockfile is not valid JSON: {lock_path}") from exc
    knobs = payload.get("knobs") if isinstance(payload, dict) else None
    if not isinstance(knobs, dict):
        raise SystemExit(f"Research-knob lockfile {lock_path} has no knobs object")
    return knobs


def write_locked_knobs(
    path: Path | None = None,
    knobs: dict[str, Any] | None = None,
    *,
    locked_as_of: str | None = None,
) -> dict[str, Any]:
    """Write a starting snapshot. Returns the knobs object that was written."""
    lock_path = LOCKED_KNOBS_PATH if path is None else Path(path)
    snapshot = snapshot_research_knobs() if knobs is None else copy.deepcopy(knobs)
    missing = [name for name in RESEARCH_KNOB_NAMES if name not in snapshot]
    if missing:
        raise ValueError(
            "Refusing to write a research-knob lock that omits " + ", ".join(missing)
        )
    payload = {
        "locked_as_of": locked_as_of or date.today().isoformat(),
        "source": "config.py",
        "note": LOCK_NOTE,
        "knobs": {name: snapshot[name] for name in RESEARCH_KNOB_NAMES},
    }
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload["knobs"]


def _apply_knobs(snapshot: dict[str, Any]) -> None:
    for name in RESEARCH_KNOB_NAMES:
        setattr(config, name, copy.deepcopy(snapshot[name]))


@contextmanager
def applied_knobs(snapshot: dict[str, Any] | None) -> Iterator[None]:
    """Point config at ``snapshot`` for the run, then restore the same objects.

    ``None`` leaves config untouched. Restoration puts back the original
    objects (not copies) so a caller that patched ``config.FACTOR_TILTS``
    still sees that dict after the run.
    """
    if snapshot is None:
        yield
        return
    saved = {name: getattr(config, name) for name in RESEARCH_KNOB_NAMES}
    _apply_knobs(snapshot)
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(config, name, value)


def prepare_knob_freeze(
    *,
    tune: bool,
    period_id: str,
    allow_unlocked_knobs: bool = False,
    lock_path: Path | None = None,
) -> KnobFreeze:
    """Decide which knobs a run may use.

    ``tune=True`` does not read the lockfile. ``tune=False`` loads it when
    present. A missing file is written from the current config as a starting
    snapshot. Drift exits unless ``allow_unlocked_knobs`` is set; that override
    keeps the live config and still marks the knobs frozen for the run.
    """
    key = str(period_id).upper()
    headline = key == "HOLD_OUT"
    if tune:
        return KnobFreeze(
            tune=True,
            headline_oos=headline,
            frozen_knobs=None,
            apply_knobs=None,
            lock_path=None,
            lock_display=None,
            lock_loaded=False,
            lock_written=False,
            knob_lock_override=False,
            knob_drift=(),
        )

    path = LOCKED_KNOBS_PATH if lock_path is None else Path(lock_path)
    live = snapshot_research_knobs()
    written = False
    if path.is_file():
        locked = load_locked_knobs(path)
    else:
        locked = write_locked_knobs(path, live)
        written = True

    drift = tuple(drifted_keys(live, locked))
    display = display_lock_path(path)
    if drift and not allow_unlocked_knobs:
        raise SystemExit(
            f"Refusing {key or period_id} because tune=False and config.py "
            f"differs from {display} on: {', '.join(drift)}. "
            "The report card loads research knobs from that lockfile. "
            "Pass --allow-unlocked-knobs to run with the live config anyway "
            "(in-run fitting stays off). Do not retune knobs after reading HOLD_OUT."
        )
    if drift and allow_unlocked_knobs:
        return KnobFreeze(
            tune=False,
            headline_oos=headline,
            frozen_knobs=live,
            apply_knobs=None,
            lock_path=path,
            lock_display=display,
            lock_loaded=False,
            lock_written=False,
            knob_lock_override=True,
            knob_drift=drift,
        )

    # Load the lock onto config for the run even when the values already match,
    # so the report card is bound to the file rather than a later edit.
    return KnobFreeze(
        tune=False,
        headline_oos=headline,
        frozen_knobs=copy.deepcopy(locked),
        apply_knobs=copy.deepcopy(locked),
        lock_path=path,
        lock_display=display,
        lock_loaded=not written,
        lock_written=written,
        knob_lock_override=False,
        knob_drift=(),
    )


def assert_knobs_still_frozen(freeze: KnobFreeze) -> None:
    """Raise when a tune=False run changed a research knob after the snapshot."""
    if freeze.tune or freeze.frozen_knobs is None:
        return
    drift = drifted_keys(snapshot_research_knobs(), freeze.frozen_knobs)
    if not drift:
        return
    raise ResearchKnobsFrozen(
        "tune=False froze research knobs, but they changed during the run: "
        + ", ".join(drift)
        + ". In-run hyperparameter updates are refused on this slice."
    )


def fit_research_knobs(tune: bool, proposed: dict[str, Any] | None = None) -> dict[str, Any]:
    """Only entry point for an in-run research-knob search.

    ``proposed=None`` returns the live snapshot and writes nothing.
    A proposal may name a subset of :data:`RESEARCH_KNOB_NAMES`. When ``tune``
    is False, any value that differs from the live knobs raises
    :class:`ResearchKnobsFrozen` and leaves config unchanged. When ``tune`` is
    True, the proposal is copied onto config.
    """
    live = snapshot_research_knobs()
    if proposed is None:
        return live
    unknown = sorted(set(proposed) - set(RESEARCH_KNOB_NAMES))
    if unknown:
        raise ValueError("Unknown research knobs: " + ", ".join(unknown))
    merged = dict(live)
    merged.update(copy.deepcopy(proposed))
    drift = drifted_keys(live, merged)
    if not tune:
        if drift:
            raise ResearchKnobsFrozen(
                "tune=False freezes research knobs; refused in-run update to "
                + ", ".join(drift)
            )
        return live
    _apply_knobs(merged)
    return snapshot_research_knobs()


def report_card_banner(period_id: str, *, tune: bool, headline_oos: bool) -> str:
    """One line for the run header and the printed performance summary."""
    key = str(period_id).upper()
    tune_bit = "tune=True" if tune else "tune=False"
    if headline_oos or key == "HOLD_OUT":
        return (
            f"{key} is the out-of-sample report card ({tune_bit}, knobs frozen). "
            "FULL is the pre-lock span used for development and tuning."
        )
    if key == "FULL":
        return (
            f"{key} is the pre-lock development span ({tune_bit}). "
            "HOLD_OUT is the out-of-sample headline report card."
        )
    frozen = "knobs frozen" if not tune else "tuning allowed"
    return (
        f"{key} ({tune_bit}, {frozen}). "
        "HOLD_OUT is the out-of-sample headline; FULL is the pre-lock development span."
    )
