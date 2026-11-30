# Historical MOFCOM export-control catalysts

Seeds for export controls that are already in force. Each row in `data/supply_shock/catalysts.csv` has its own `catalyst_id`, status `held`, kind `statutory_regulatory`, and `n_extensions` 0. `notice_days` is the calendar-day gap from `announced_date` to `effective_date`. These rows sit beside the 2026–27 `mofcom_ga_ge_sb` versions and do not replace them.

## Seeds

| catalyst_id | Announced | Effective | Notice days | Instrument |
|---|---|---|---|---|
| mofcom_ga_ge_2023 | 2023-07-03 | 2023-08-01 | 29 | MOFCOM/Customs Announcement No. 23 of 2023. Export controls on gallium and germanium items. |
| mofcom_graphite_2023 | 2023-10-20 | 2023-12-01 | 42 | MOFCOM/Customs Announcement No. 39 of 2023. Export controls on high-purity artificial graphite and natural flake graphite. |
| mofcom_sb_2024 | 2024-08-15 | 2024-09-15 | 31 | MOFCOM/Customs Announcement No. 33 of 2024. Export controls on antimony and superhard-material items. 2024-09-15 was a Sunday. |
| mofcom_us_dualuse_2024 | 2024-12-03 | 2024-12-03 | 0 | MOFCOM Announcement No. 46 of 2024. Tightening of dual-use export controls toward the United States, including in-principle denial for gallium, germanium, antimony, and superhard materials. |
| mofcom_re_mh_2025 | 2025-04-04 | 2025-04-04 | 0 | MOFCOM/Customs Announcement No. 18 of 2025. Export controls on medium and heavy rare-earth items (Sm, Gd, Tb, Dy, Lu, Sc, Y). |

## Official URLs

- Gallium and germanium, announced 2023-07-03, effective 2023-08-01: https://www.mofcom.gov.cn/zcfb/dwmygl/art/2023/art_52b9a321087f402bb3d310d18b07967e.html
- Graphite, announced 2023-10-20, effective 2023-12-01: https://www.mofcom.gov.cn/zcfb/blgg/art/2023/art_f6b1bc49e2c8482f8eb749012bc66dec.html
- Antimony, announced 2024-08-15, effective 2024-09-15: https://www.mofcom.gov.cn/zwgk/zcfb/art/2024/art_a4711acb06364199a3c5a06d7f2be6d8.html
- US dual-use tightening, announced and effective 2024-12-03: https://www.mofcom.gov.cn/zwgk/zcfb/art/2024/art_3d5e990b43424e60828030f58a547b60.html
- Medium and heavy rare earths, announced and effective 2025-04-04: https://www.mofcom.gov.cn/zfxxgk/fdzdgknr/ztfl/blgg/art/2025/art_41ba05e0a9f24635a5fbc182b58aec00.html
- English text of the medium and heavy rare-earth announcement: https://english.mofcom.gov.cn/Policies/AnnouncementsOrders/art/2025/art_0dd87cbee7b045bf93fabe6ab2faceee.html

## Linked ETFs

Book tickers only. The list is not expanded past the sleeve already used for that material on the catalyst calendar.

- `REMX` for gallium/germanium, antimony, the December 2024 US dual-use tightening, and the April 2025 medium/heavy rare-earth controls. SMH and SOXX would also fit gallium and germanium as chip metals. They are left off so these seeds match the existing Ga/Ge/Sb rows.
- `LIT` for the 2023 graphite controls. Spherical and flake graphite are battery-anode inputs. `BATT` is also in the book and is not linked on this row.
