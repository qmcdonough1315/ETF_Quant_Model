# Watch dates from the 4 Dec 2026 supply-chain briefing

Attributed excerpt for `data/supply_shock/catalysts.csv`. The EQ-H2 prompt (Dec 7 review) is the source of truth for these row fields; Cher’s Briefing #4 path was not available on the agent VM, so this note records only the prompt’s stated facts (plus dates already named in Marky’s 6 Dec weekly upload where they overlap). Nothing beyond those was invented.

`announced_date` for the new rows below is 2026-12-04.

## Seeded

| Hard date | Catalyst id | Kind | Linked names | Linked ETFs in this book |
|---|---|---|---|---|
| 31 Dec 2026 | spacex_tceq_construction | statutory_regulatory | BE | XLU |
| 31 Dec 2026 | skc_absolics_glass_core_qual | corporate_macro | SKC;Absolics | SMH |
| 1 Jan 2027 | nittobo_tglass_fukushima_start | corporate_macro | 3110.T | SMH;SOXX |
| 15 Jan 2027 | ferc_pjm_miso_comments | statutory_regulatory | PJM;MISO | GRID;XLU |

Window notes from the EQ-H2 prompt:

- Nittobo Fukushima T-glass start window 2027-01-01..2027-03-31; calendar `effective_date` is 2027-01-01.
- SKC/Absolics glass-core qualification is a window due by end-2026; calendar `effective_date` is 2026-12-31.

The 6 Dec weekly upload also names SpaceX TCEQ construction from 31 Dec, Nittobo Fukushima T-glass start Jan–Mar 2027, and SKC/Absolics as a substrate falsifier.

## Outcome on an existing row

- `ferc_isone_er27_484`: status `held`; outcome `comment deadline passed; FERC has not ruled` (EQ-H2 prompt text attributed to Briefing #4).
