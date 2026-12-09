# Indicator quotes used for inventory / shortage prints

Copied from Cher Briefing #4 (4 Dec 2026) so `data/supply_shock/indicator_quotes.csv` does not read anything outside this repo. `tracked-bottlenecks.md` was not available in this environment; rows below are only the dated facts named in EQ-M3 / Briefing #4. Dates are required. Ranges use `value_low` / `value_high`.

Bottleneck names match the Briefing #4 risk-matrix labels and are linked by name only (no new exposure pipeline).

## Seeded

### HBM & DRAM

KB Securities (1 Dec), via Seoul Economic Daily:

> KB Securities (1 Dec) puts DRAM demand fulfilment at 50-60% and NAND at 60-70%, with memory inventories below 10 days.

| Date | Metric | Values | direction_good |
|---|---|---|---|
| 2026-12-01 | memory_inventory_days | 0–10 days (`<10`) | higher |
| 2026-12-01 | dram_demand_fulfilment_pct | 50–60 pct | higher |
| 2026-12-01 | nand_demand_fulfilment_pct | 60–70 pct | higher |

### ABF film & IC substrates

Two separate 2027 high-end gap prints (same metric, two as-of dates):

> Morgan Stanley (14 Oct, newly noted) forecast shortfalls of 9.3% in 2027 …

> DIGITIMES Research (2 Dec) … puts the supply gap as high as 40% …

| Date | Metric | Values | Source | confidence |
|---|---|---|---|---|
| 2026-10-14 | high_end_abf_gap_2027_pct | 9.3–9.3 pct | Morgan Stanley | medium |
| 2026-12-02 | high_end_abf_gap_2027_pct | 40–40 pct | DIGITIMES Research | medium |

`direction_good=lower` (a smaller gap is better). DIGITIMES is paywalled and cited from its public summary in Briefing #4, so confidence is medium.

### Optical fiber

Briefing #4 matrix / EQ-M3 seed:

> 180M fiber-km shortfall in 2026 …

| Date | Metric | Values | Source |
|---|---|---|---|
| 2026-12-03 | fiber_gap_2026_core_km | 180,000,000–180,000,000 core_km | TrendForce via EE Times Taiwan |

`direction_good=lower`.

### Power transformers & HV switchgear

Briefing #4 method note (newly noted older print):

> Wood Mackenzie 30 Oct (US transformer waits at 162 weeks).

| Date | Metric | Values | Source |
|---|---|---|---|
| 2026-10-30 | us_transformer_wait_weeks | 162–162 weeks | Wood Mackenzie |

`direction_good=lower`.
