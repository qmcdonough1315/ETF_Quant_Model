"""IV Rank helpers from a stored ATM IV history."""

from __future__ import annotations

from typing import Optional

import pandas as pd


def iv_rank_from_series(iv_history: pd.Series, current_iv: Optional[float] = None) -> Optional[float]:
    """
    Classic IV Rank: 100 * (current - min) / (max - min) over the provided window.
    `iv_history` should already be truncated to the lookback (e.g. ~252 sessions).
    """
    s = pd.to_numeric(iv_history, errors="coerce").dropna()
    if s.empty:
        return None
    cur = float(current_iv) if current_iv is not None else float(s.iloc[-1])
    lo = float(s.min())
    hi = float(s.max())
    if hi <= lo or not (cur == cur):
        return None
    return 100.0 * (cur - lo) / (hi - lo)
