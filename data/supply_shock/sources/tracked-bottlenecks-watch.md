# Tracked-bottleneck watch dates used for the catalyst calendar

Copied from the 27 Nov 2026 desk notes (Briefing #3) so `data/supply_shock/catalysts.csv` does not read anything outside this repo. Only the facts the calendar seeds are kept here.

Status vocabulary in the source notes: Worsening / Tight / Tight, stable / Easing / Watch / Resolved / Policy deadline.

## Policy-deadline rows

| Bottleneck | Status in the 27 Nov notes | Last change |
|---|---|---|
| Gallium | Policy deadline 27 Jan 2027; EU price easing | 2026-11-24 (MOFCOM extension) |
| Germanium | Policy deadline 27 Jan 2027; China price rising | 2026-11-24 (MOFCOM extension) |
| Antimony | Policy deadline 27 Jan 2027 | 2026-11-24 (MOFCOM extension) |
| Rare earths (NdFeB, Dy/Tb) | Tight, prices rising; policy deadline 10 Jan | 2026-11-25 |
| State siting moratoria and permits | Worsening; TX TCEQ permits resumed 17 Nov, grid hold to ERCOT 10 Dec report | 2026-11-17 (correction logged 2026-11-27) |
| US export licensing for AI compute (BIS IFR) | New | 2026-11-19 |

## Watch dates that became catalyst rows

Undated monthly, quarterly, weekly, and ongoing watches were not seeded.

- 27 Jan 2027: End of China's extended suspension of the US Ga/Ge/Sb/superhard ban (announced 24 Nov 2026). Lapse means refusal in principle for US-bound licences.
- 10 Dec 2026: ERCOT Batch Zero eligibility report filed with PUCT.
- 17 Dec 2026: PUCT discussion of that report.
- Dec 2026: Micron FQ1 results (late Dec) on HBM 2028 contract coverage and pricing. The 29 Nov weekly pins the print to 17 Dec 2026; that dated row uses the weekly source.
- 24 Dec 2026: DOE implementing rules under EO 14421, including whether data-center substations count as bulk power and the pre-qualified vendor list.
- 10 Jan 2027: End of China's suspension of the Oct 2025 rare earth, battery, and superhard package, and the US–China truce end date.
- Jan 2027: Pentagon ban on China-linked NdFeB/SmCo magnets. The 29 Nov weekly pins the start to 10 Jan 2027; that dated row uses the weekly source.
- 4 Dec 2026: FERC comment deadline on the ISO-NE large-load filing (ER27-484). PJM asked for a 60-day comment period on ER27-531; that request is not a fixed date and is not a row.
- 12 Jan 2027: Texas Legislature convenes (moratorium pledge).
- 19 Jan 2027: Texas governor-elect inauguration (moratorium pledge).
- 19 Jan 2027: BIS IFR comment deadline.
- 17 Feb 2027: 90-day licence deadline for data centers serving D:5/Macau-headquartered customers. The watch list marks this with a tilde.

## Ga/Ge/Sb versions

The 20 Nov change log says no extension of Notice 72 had been published as of 20 Nov, so 27 Nov 2026 was still the standing expiry. The 27 Nov change log says MOFCOM extended the US-ban suspension to 27 Jan 2027, announced 24 Nov. That is three days' notice before the 27 Nov expiry.

- Version 1 effective date is 2026-11-27, status superseded. Its `announced_date` in the calendar is 2026-11-19, the baseline date by which the 27 Nov expiry was already the standing deadline. The original MOFCOM notice date is not in these notes.
- Version 2 effective date is 2027-01-27, announced 2026-11-24, notice_days 3, status active, n_extensions 1.

## Announced-date rule for the other watch rows

Where these notes state the effective date but not a separate publication date, `announced_date` is 2026-11-27 (Briefing #3), except the BIS IFR row, whose last-change and Federal Register date are 2026-11-19. That is the earliest date these notes show the deadline was known. It is not always the original legal publication date.
