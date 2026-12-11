# Weekly sector screen

A deterministic, report-only screen of the 11 SPDR sector ETFs against SPY. It
runs after the Friday close and writes two files for the week-ending date:

- `<out-dir>/YYYY-MM-DD.md`: summary (as-of, regime, flags), ranking table, ratios, macro, and the rules.
- `<out-dir>/YYYY-MM-DD.csv`: one row per sector with every numeric column.

The screen doesn't touch `main.py`, the weekly factor/ETF workflow, Supabase, or Alpaca.

## Run

```bash
pip install -r requirements.txt

# Most recent completed Friday (America/New_York, settled at 18:00 ET)
PYTHONPATH=. python3 scripts/run_sector_screen.py

# A specific week, written to Quinn's desk folder
PYTHONPATH=. python3 scripts/run_sector_screen.py --asof 2026-12-04 \
  --out-dir /workspace/markets/sectors/screen/

# Rebuild from the local cache only (no network)
PYTHONPATH=. python3 scripts/run_sector_screen.py --asof 2026-12-04 --offline
```

| Flag | Default | Meaning |
|---|---|---|
| `--asof` | most recent completed Friday | Week-ending date. A date that hasn't closed yet is rejected. |
| `--out-dir` | `data/sector_screen/` | Where the `.md` and `.csv` go. |
| `--cache-dir` | `data/sector_screen/cache/` | Last downloads; used when a download fails. |
| `--offline` | off | Read the cache only. |

`data/sector_screen/` is git-ignored. The exit status is 0 when the files were
written with prices, 1 when they were written but SPY or every sector was
missing, and 2 for a bad `--asof`.

## Data (free, no API keys)

| Input | Source |
|---|---|
| Sector ETFs, SPY, RSP, CPER, GLD | Yahoo adjusted daily closes (`yfinance`) |
| 2s10s `T10Y2Y`, 10y real yield `DFII10`, HY OAS `BAMLH0A0HYM2`, broad dollar `DTWEXBGS` | FRED via `modules.data_ingestion._download_fred_levels` (keyless) |
| Copper/gold | CPER / GLD closes. FRED dropped its LBMA gold series, and FRED copper is monthly. |
| ISM new orders | **Missing.** ISM data left FRED in 2016; no proxy is substituted. |
| % of holdings above 50/200 DMA | **Blank.** There is no free point-in-time holdings source. |

A series that fails to download falls back to the cache. If there's no
data at all, it's marked `missing` and the run still completes.

## Point in time

- Price rows after the as-of date are dropped before any calculation. Dividend
  adjustments Yahoo makes after the as-of date rescale whole history blocks and
  leave returns between earlier dates unchanged.
- A FRED print is used only if it's dated on or before (as-of minus the
  publication lag): 1 day for rates and OAS, 7 days for the weekly H.10 dollar.
  Its obs date is printed in the report.

## Rules

All thresholds live in `sector_screen/universe.py`. The rules are written out in
`sector_screen/screen.py` (`REGIME_RULES`, `FLAG_RULES`), and every `.md` prints them.

- **RS vs SPY (n weeks):** `(1 + r_sector) / (1 + r_SPY) - 1`. The lookback is
  the last session on or before `t - 7n` days. The rank is the order of the mean
  of the 1w, 4w, and 12w RS ranks.
- **Defensives/cyclicals:** the geometric mean of XLP, XLU, and XLV over the
  geometric mean of XLY, XLI, and XLF.
- **Regime:** four growth votes (defensives/cyclicals falling, copper/gold
  rising, HY OAS tightening, RSP/SPY rising). The trend score sums the 12w votes
  and the momentum score sums the 4w votes. Trend > 0 with momentum > 0 is
  expansion, trend > 0 with momentum ≤ 0 is slowdown, trend ≤ 0 with momentum ≤
  0 is contraction, and trend ≤ 0 with momentum > 0 is recovery. With fewer than
  3 inputs on either axis the regime is undetermined.
- **Flags (at most 3):** "rotating in" means 4w RS > 0 and rising week over
  week, with 12w RS ≤ +1%. "Rolling over" is the mirror. Candidates are ranked
  by |4w RS − 12w RS|.

## Tests

```bash
PYTHONPATH=. python -m pytest tests/test_sector_screen.py -q
```

The tests use synthetic frames and a committed fixture (`tests/fixtures/sector_screen/`,
real closes and FRED prints through 2026-12-04). They make no network calls.
