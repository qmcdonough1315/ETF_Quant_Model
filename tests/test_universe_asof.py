"""Point-in-time ETF universe: 12-month seasoning and delist dates."""

from __future__ import annotations

import pandas as pd
import pytest

import config
from modules.point_in_time import load_etf_universe_history, universe_asof


def _history() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"ticker": "OLD", "inception_date": "2000-01-31", "delist_date": ""},
            {"ticker": "EXACT", "inception_date": "2019-01-31", "delist_date": ""},
            {"ticker": "LATE", "inception_date": "2019-02-01", "delist_date": ""},
            {"ticker": "DEAD", "inception_date": "2000-01-31", "delist_date": "2019-12-31"},
            {"ticker": "TODAY", "inception_date": "2000-01-31", "delist_date": "2020-01-31"},
            {"ticker": "SOON", "inception_date": "2000-01-31", "delist_date": "2020-02-01"},
            {"ticker": "future", "inception_date": "2021-06-01", "delist_date": ""},
        ]
    )


def test_universe_asof_requires_twelve_months_and_no_delist():
    # As-of 2020-01-31, the 12-month cutoff is 2019-01-31.
    got = universe_asof("2020-01-31", history=_history())
    assert got == ["EXACT", "OLD", "SOON"]


def test_universe_asof_includes_name_the_day_it_seasons():
    # LATE listed 2019-02-01, so it seasons on 2020-02-01 and not the day before.
    assert "LATE" not in universe_asof("2020-01-31", history=_history())
    assert "LATE" in universe_asof("2020-02-01", history=_history())


def test_delist_on_the_asof_date_excludes_the_name():
    names = universe_asof(pd.Timestamp("2020-01-31"), history=_history())
    assert "TODAY" not in names
    assert "DEAD" not in names
    assert "SOON" in names


def test_shipped_history_covers_current_survivors():
    hist = load_etf_universe_history()
    assert list(hist.columns) == ["ticker", "inception_date", "delist_date"]
    missing = sorted(set(config.ETF_POPULATION) - set(hist["ticker"]))
    assert missing == []
    assert hist["inception_date"].notna().all()
    # Shipped file is the survivor list only. Delisted names are appended later.
    assert hist["delist_date"].isna().all()
    assert hist["ticker"].is_unique

    asof = pd.Timestamp("2019-01-31")
    eligible = set(universe_asof(asof, history=hist))
    cutoff = (asof - pd.DateOffset(months=12)).normalize()
    too_new = set(hist.loc[hist["inception_date"] > cutoff, "ticker"])
    assert too_new
    assert too_new.isdisjoint(eligible)
    assert "SPY" in eligible
    assert "VOO" in eligible
    # Recent listings must not be eligible at the start of the FULL window.
    assert "OAKM" not in eligible
    assert "AQEC" not in eligible
    oakm = hist.loc[hist["ticker"] == "OAKM", "inception_date"].iloc[0]
    assert oakm >= pd.Timestamp("2024-01-01")


def test_min_listed_months_rejects_negative():
    with pytest.raises(ValueError):
        universe_asof("2020-01-31", history=_history(), min_listed_months=-1)
