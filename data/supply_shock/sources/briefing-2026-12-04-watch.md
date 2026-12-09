# Watch dates from Cher Briefing #4 (4 Dec 2026)

Attributed excerpt for `data/supply_shock/catalysts.csv`. Facts below are taken from the Project upload of Cher’s **AI Infrastructure Bottlenecks — Weekly Briefing #4 (4 Dec 2026)** (`uploads/DuckDuckGo.pdf`) and from the EQ-H2 calendar row specs. Outcome strings stay exactly as in the EQ-H2 prompt.

`announced_date` for the new rows below is 2026-12-04.

## Seeded

| Hard date | Catalyst id | Kind | Linked names | Linked ETFs in this book |
|---|---|---|---|---|
| 31 Dec 2026 | spacex_tceq_construction | statutory_regulatory | BE | XLU |
| 31 Dec 2026 | skc_absolics_glass_core_qual | corporate_macro | SKC;Absolics | SMH |
| 1 Jan 2027 | nittobo_tglass_fukushima_start | corporate_macro | 3110.T | SMH;SOXX |
| 15 Jan 2027 | ferc_pjm_miso_comments | statutory_regulatory | PJM;MISO | GRID;XLU |

### Briefing #4 support

- **FERC PJM/MISO (15 Jan 2027).** Policy dates and “What to watch next”: “15 Jan: FERC large-load comments close (PJM, MISO)”; “15 Jan 2027 FERC large-load comment deadlines (PJM, MISO). All six RTOs have filed; FERC has not ruled. ISO-NE comments were due 4 Dec.”
- **Nittobo Fukushima T-glass.** “Nittobo's Fukushima T-glass building is due to start production in Jan-Mar 2027.” Calendar `effective_date` is the window start 2027-01-01 (EQ-H2).
- **SKC/Absolics glass-core.** “SKC/Absolics final validation (targeted by end-2026)” / glass-core qualification before year-end. Calendar `effective_date` is 2026-12-31 (EQ-H2 end-2026 window).
- **SpaceX / TCEQ / Bloom.** Briefing #4: SpaceX filed with the TCEQ for ~4.3 GW of Bloom fuel cells at Starbase; no deal confirmed. The calendar’s **31 Dec 2026 construction** effective date is from the EQ-H2 seed / Marky 6 Dec weekly (not a hard date in Briefing #4); the briefing supplies the SpaceX–TCEQ–Bloom context and `announced_date` 2026-12-04.

## Outcome on an existing row

- `ferc_isone_er27_484`: status `held`; outcome `comment deadline passed; FERC has not ruled` (EQ-H2 prompt string). Briefing #4: ISO-NE large-load comments were due 4 Dec; comments run from 4 Dec (ISO-NE) to 15 Jan 2027 (PJM, MISO); “FERC has not ruled.”
