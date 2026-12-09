# Material price quotes used for the ex-China premium file

Copied from the 19 Nov, 20 Nov, 27 Nov, and 4 Dec 2026 supply-chain briefings so `data/supply_shock/material_prices.csv` does not read anything outside this repo.

A row is seeded only when a briefing states one price on a calendar day (or a dated range stored as `price_low` / `price_high` with `price` = midpoint). Region `china` is a China print (FOB China, CIF China, or a domestic yuan quote). Region `europe` is a CIF Europe print. Region `ex_china` is a print outside China that the briefing does not call a Europe CIF quote. Chip and memory contract prices are not in this file.

Every row carries a `series` label (for example `smm_fob`, `benchmark_cif_europe`, `komis_international`) and a `grade` when the briefing states one (for example `99.99`, `30pct_ore`). Premiums only pair the same material and grade.

## Seeded

### Dysprosium oxide

From the 27 Nov briefing (SMM):

> Dysprosium oxide FOB China was $328/kg on 25 Nov, up 6.5% in four weeks and above the 25 Feb peak of $327/kg.

The same briefing's China domestic print (SMM):

> In China, dysprosium oxide was ¥1,610/kg on 26 Nov, up 14.2% since 23 Oct.

From the 20 Nov briefing (Platts):

> Platts Dy oxide CIF North America about $4,100/kg (30 Oct).

From Briefing #4 (4 Dec, SMM rare-earth weekly review):

> Dy oxide FOB China averaged $326/kg on 2 Dec, from $328 on 25 Nov.

> This week China Dy oxide fell to 1.50-1.55M yuan/t and Tb oxide to 6.50-6.58M yuan/t, as high-priced deals stalled.

The 1.50–1.55M yuan/t Dy print is stored as `price_low=1500000`, `price_high=1550000`, `price=1525000` (midpoint), unit `t`, series `smm_domestic`. The Tb oxide range is stored the same way under material `terbium_oxide`.

### Gallium and germanium

From the 27 Nov briefing (Benchmark):

> Gallium metal (99.99%, CIF Europe) fell 9% to $3,150/kg on 26 Nov, from $3,450/kg two weeks earlier. That is still about 2.8x the Q4 2025 ex-China average. Germanium metal (CIF Europe) held at $15,500/kg, about 2.7x.

The $3,450/kg print is two weeks before 26 Nov 2026, so its date in the CSV is 2026-11-12. The $15,500/kg print sits in that same 26 Nov note, so its date is 2026-11-26. Gallium carries grade `99.99` and series `benchmark_cif_europe`.

From the 27 Nov briefing (100ppi). The 16 Nov print is the one the 20 Nov briefing (SMM) already stated:

> In China, germanium kept rising: the 100ppi benchmark was ¥30,666.67/kg on 27 Nov. It was ¥30,000/kg on 16 Nov.

The 20 Nov wording of that earlier print: "Chinese germanium ingot reached ¥30,000/kg on 16 Nov, up from ¥23,750 in early August".

From Briefing #4 (4 Dec, KOMIS):

> The international germanium price (99.99%) hit $6,125/kg on 2 Dec, up 99.2% y/y (KOMIS).

> These are different price series from Benchmark's $15,500/kg CIF Europe, so do not compare them directly.

That KOMIS print is series `komis_international`, grade `99.99`, region `ex_china`.

### Tantalum

From the 19 Nov briefing (TrendForce):

> tantalum ingot rose from RMB 2,600/kg at end-2025 to RMB 6,650/kg by 11 Aug 2026

From Briefing #4 (4 Dec, SMM market review):

> 30% tantalum ore CIF China was $198-203/lb on 3 Dec, down from $220-225/lb on 19 Nov; trading is thin.

Stored as material `tantalum_ore`, grade `30pct_ore`, `price_low=198`, `price_high=203`, `price=200.5` (midpoint), unit `lb`, series `smm_cif_china`.

### Other single prints

From the 20 Nov briefing (CCMN):

> Antimony is weak at ¥86,000/t (18 Nov).

From the 20 Nov briefing (Bloomberg via Mining.com). The sentence is about LME copper:

> It settled at $12,526/t on 19 Nov, against a September record of $14,875.

From the 27 Nov briefing (The Edge/Reuters):

> LME three-month copper fell to $11,682/t intraday on 25 Nov, the lowest since 18 Dec 2025.

## Not seeded

Quoted, but not one price on a named day, or already superseded by a dated Dec 4 range:

- Gallium Rotterdam $1,800–1,900/kg on 18 Mar 2026, and $265–301/kg in July 2023 (19 Nov). Range without a Dec 4 seed request.
- Germanium Rotterdam $6,500–8,000/kg on 18 Mar 2026, and $1,350–1,400/kg in July 2023 (19 Nov). Range.
- Ex-China terbium oxide $5,000–8,000/kg and dysprosium oxide $2,500–3,500/kg in the week to 1 Oct 2026 (19 Nov). Range.
- Europe dysprosium oxide $3,300–4,200/kg and terbium oxide $7,300–8,300/kg (27 Nov). Range, and no day.
- Terbium oxide FOB $1,252/kg "in the week" (27 Nov). No day.
- China germanium ¥23,750 "in early August" (20 Nov). No day.
- Tantalum RMB 2,600/kg "at end-2025" (19 Nov). No day.
- LME copper September record $14,875 (20 Nov). No day.
- Yangshan premium $500/t (20 Nov). A premium, not a regional price, and no day.
- China APT FOB $2,000–2,700/mtu on 19 Nov, and Rotterdam APT about $2,600–2,950/mtu mid-Nov. Ranges.
- Helium spot $600–1,200+/Mcf and neon about $4.50/m³ (19 Nov). Range, or no day.
- Tantalum ore $220–225/lb on 19 Nov (27 Nov / Briefing #4 prior). Range superseded as the Dec 4 seed by the 3 Dec $198–203 print.
