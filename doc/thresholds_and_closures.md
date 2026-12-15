# Thresholds and closure data: literature and data review

Workstream B of [revision_plan.md](revision_plan.md) (R3-1, R3-3, R3-4, R2-M3).
Last updated: 2026-12-14

**Summary.** None of the six current thresholds has a traceable Gulf of Maine (GoM) source. Several come from other regions or other species (Iberian *Dinophysis*, Florida *K. brevis*), and one (*Pseudo-nitzschia* 13,000 cells/L) has no source we could find. For *Alexandrium* and both *Dinophysis* species, the warning threshold is **below the IFCB single-cell detection limit**, so the warning label is really presence/absence. Most *Alexandrium* positives in the raw data come from southern New England embayments (Salt Pond, MVCO), not the GoM proper. For closures, an independent record exists from 1978–2011 (Kleindinst), map-level from 2005–2012 (WHOI), and a patchy API record from 2011–2026 (HABhub). The 2017–2025 period needs state data.

---

## 1. Current thresholds and their stated basis

Defined (duplicated) in `SPECIES_THRESHOLDS` in four scripts: `scripts/hybrid_ml/C1.0`, `C2.0`, `C2.1`, `R1.0`. The docstring says "literature-grounded", but no references are given.

| Taxon | Warning | Closure | Likely origin (our best reconstruction) |
|---|---|---|---|
| *Alexandrium catenella* | 100 | 300 | MWRA caution level 100 cells/L (wastewater contingency, not shellfish); ~200–300 cells/L GoM toxicity association |
| *Dinophysis acuminata* | 200 | 500 | Iberian (Galicia/Portugal) management warning levels for *D. acuminata* |
| *Dinophysis norvegica* | 200 | 500 | Copied from *D. acuminata*; not validated for *D. norvegica* |
| *Karenia* spp. | 1,000 | 5,000 | Florida FWC/NSSP levels for ***K. brevis*** (background ≤1,000; shellfish closure ≥5,000). GoM taxon is *K. mikimotoi* |
| *Pseudo-nitzschia* spp. | 2,000 | 13,000 | 2,000 matches Maine DMR "large cell" trigger (unverified); **13,000 not found in any source** |
| *Margalefidinium* | 1,000 | 6,000 | Not found |

---

## 2. Literature, per taxon

### *Alexandrium catenella* (PSP)
- **Regulatory trigger is toxin-based**: closure at 80 µg STX eq / 100 g shellfish meat (Kleindinst et al. 2014; Anderson et al. 2014).
- **Cell–toxicity links in the GoM:**
  - ~200 cells/L associated with toxicity above the regulatory limit (Keafer et al. 2002, cited in Ralston et al. 2026).
  - Ralston et al. (2026, *Harmful Algae* 103245): modelled cells vs observed toxicity gives 80 µg STX eq / 100 g ≈ **200–300 cells/L**; from moored ESPs (2014–2018) the cell-to-toxicity factor ≈ 0.1, i.e. threshold ≈ **800 cells/L**, with toxicity lagging cells by ~2 days.
  - Elsewhere: 300–400 cells/L in Alaska (Vandersea et al. 2018); Puget Sound basin-specific 80–4,500 cells/L (AEM 76:4647).
- **Maine DMR phytoplankton alert diagram (updated 2022-06-30)**: *Alexandrium* ≥ 1 cell/L triggers shellfish testing. *(From search snippet only; the PDF returned 403. Verify manually.)*
- **Bering/Chukchi IFCB + OLCI (2025)**: used 1,000 / 3,000 / 10,000 cells/L classes, noting risk persists below 1,000.
- **Verdict:** 100/300 is in the right range for toxicity risk but below what a single IFCB sample can resolve (§3). A defensible scheme is **presence (detection-limited) → ~200–300 (toxicity-relevant, Keafer/Ralston) → ~800–1,000 (ESP-based / Bering class)**, evaluated on volume-pooled daily concentrations.

### *Dinophysis acuminata* and *D. norvegica* (DSP)
- **Regulation is toxin-based**: 0.16 ppm okadaic acid equivalents in shellfish.
- **200/500 cells/L** are Iberian management warning levels for *D. acuminata* (Toxins 2024, 16:204, early warning review). They are not GoM-validated.
- *D. norvegica* in the GoM: 2016 samples > 2,000 cells/L, max **54,300 cells/L**; precautionary closures 2016 and 2018; toxin is DTX1-related (Toxins 2020, 12:533).
- US survey (Ayache et al. 2023, *J. Phycol.*): high cell counts (> 10⁵ cells/L, NE/Mid-Atlantic) do not always lead to shellfish toxicity.
- Maine DMR diagram: *Dinophysis* / *P. lima* trigger possibly ≥ 15,000 cells/L. *(Snippet only; verify.)*
- First DSP closure in New England: Maine 2016; Massachusetts (Nauset) 2017; Maine again 2018; MA precautionary 2019 (WHOI Northeast HAB).
- **Verdict:** 200/500 gives 48% "positives" for *D. acuminata* in raw data (§3), which is not a bloom definition. Use a GoM trigger (once verified) or data-driven high percentiles, and state that cells are a weak toxicity proxy.

### *Pseudo-nitzschia* spp. (ASP)
- Regulation: 20 ppm domoic acid in shellfish (FDA).
- Maine DMR: testing triggered when counts reach set levels; candidate **> 2,000 large / > 15,000 small cells/L** *(snippet; verify)*. After 2016 DMR lowered the trigger counts and allowed snap closures.
- Rhode Island: 20,000 cells/L action threshold (URI).
- Washington: ≥ 3×10⁴ (large species), ≥ 10⁶ (small) cells/L.
- GoM first DA closure Sept 2016 (Eastern Maine, 129 ppm); closures nearly annual since (Clark et al. 2019; WHOI Northeast HAB).
- **Verdict:** 13,000 has no source. IFCB is genus-level and cannot separate large/small cells. Candidate: **2,000 (conservative, large-cell trigger)** and **15,000–20,000 (small-cell / RI action level)**, with the size limitation stated.

### *Karenia* spp.
- Our 1,000/5,000 are **Florida *K. brevis*** levels (FWC: background ≤ 1,000; shellfish closure ≥ 5,000), linked to brevetoxin/NSP.
- GoM taxon is **_K. mikimotoi_**: no human-health toxin regulation; harm is fish/shellfish mortality and hypoxia at very high biomass. Casco Bay 2017: 44 million cells/L with clam die-off; Penobscot Bay 2026: > 50 million cells/L (Maine DMR). Mortality associations typically ~10⁵ cells/L or more (Wolny et al. 2024).
- **Verdict:** current thresholds are for the wrong species. Either use an ecological-impact threshold (~10⁵ cells/L) or move *Karenia* to exploratory/regression only.

### *Margalefidinium polykrikoides*
- No regulatory threshold; ichthyotoxic "rust tides"; blooms reach millions of cells/L (WHOI Northeast HAB; Chesapeake > 4×10⁷ cells/L).
- **Verdict:** 1,000/6,000 is unsourced. It is already regression-only; keep it exploratory and say so.

---

## 3. What the IFCB data says about these thresholds

Raw HABHub export (`raw_data/IFCB/habhub_IFCB_GOM.csv`, 331k–332k samples, not yet the matched dataset):

| Taxon | nonzero % | p05 nonzero | median nonzero | p95 nonzero | % > warning | % > closure |
|---|---|---|---|---|---|---|
| *A. catenella* | 16.0 | 230 | 630 | 86,640 | 16.0 | 12.6 |
| *D. acuminata* | 48.5 | 224 | 627 | 19,958 | 48.5 | 28.5 |
| *D. norvegica* | 8.3 | 220 | 365 | 1,926 | 8.3 | 2.6 |
| *Karenia* | 26.4 | 228 | 610 | 8,505 | 9.3 | 2.5 |
| *Margalefidinium* | 10.5 | 222 | 741 | 12,497 | 4.4 | 1.1 |
| *Pseudo-nitzschia* | 69.5 | 233 | 1,286 | 15,073 | 26.3 | 4.2 |

- **Detection limit:** the smallest nonzero values cluster at ~220–230 cells/L, i.e. one imaged cell. For *Alexandrium* and both *Dinophysis*, the **warning label equals "≥1 cell seen"**, and for *Alexandrium* the closure label (300) is nearly the same.
- **Site dominance (*Alexandrium*, samples > 300 cells/L):** MVCO 19,230; Salt Pond 12,674 (6,384 > 10⁴); Bowdoin/Harpswell 4,513; Fiddlers Cove 2,384; NESLTER 1,994; GoM cruises ~0. Most positives are **south of Cape Cod or in small embayments** that are sub-pixel for OLCI (300 m). This directly bears on R3 and must be checked in the matched dataset.
- MVCO showing *Alexandrium* in 20% of samples should be checked for classifier false positives.

**To do (EDA):** recompute this on the matched composite dataset; pool samples per day as total cells / total volume to lower the detection limit; report positives per site and per region (GoM proper vs southern New England).

---

## 4. Closure and toxicity data sources

| Source | Period | Content | Use for us |
|---|---|---|---|
| Kleindinst et al. 2014 (DSR-II 103:277) | 1978–2011 | Annual km of PSP closure ME/NH/MA; Levels 1–3 (0–200 / 201–400 / 401–600 km) | Framing for risk classes; no overlap with IFCB years |
| Anderson et al. 2014 (DSR-II 103:264), HAB Index | 1978–2011 | Maine DMR mussel toxicity, E/W Maine index | Method for an annual toxicity index |
| WHOI Northeast HAB: [PSP Closure Maps](https://northeasthab.whoi.edu/archive/psp-closure-maps/) | 2005–2012 | Annual closure map images | Pre-IFCB; context only |
| WHOI Northeast HAB: [forecasts](https://northeasthab.whoi.edu/habs/forecasting/2021-forecast/) | 2008–2022 | Seasonal forecast category (small/moderate etc.) | Annual severity labels: 2016, 2017, 2019 small; 2020 low–moderate |
| Ralston et al. 2026 (*Harmful Algae* 103245) | hindcast 1994–2018; notes to 2024 | Coastal toxicity vs model; 2023 minimal, 2024 moderate | Recent annual severity; cell–toxicity relationships |
| **HABhub API `area-closures`** (`https://habhub-api.whoi.edu/api/v1/area-closures/`) | 2011–2026 | 146 harvest-area polygons (MA, ME, NH) with closure/opening notices, year, causative organism, effective date | **Directly usable after cleaning**; snapshot saved to `raw_data/closures/habhub_area_closures_2026-12-14.json` |
| Mass.gov [biotoxin notices](https://www.mass.gov/lists/biotoxin-notices) | 2013–2026 | 89 notice PDFs (PSP + DSP), title gives date, action, growing areas | Fill MA gaps; index saved to `raw_data/closures/massgov_biotoxin_notices_2026-12-14.csv` |
| Maine DMR GIS, current closures (`gis.maine.gov/mapservices/.../DMR_Public_Health_Current_Shellfish_Closures/MapServer`, layers 9–12) | current only | Biotoxin closure polygons by species group, `D_APPROVED` / `D_REPEALED` | Empty in Dec 2026 (no active closures); no history. Could be polled during the season |
| Maine DMR GIS, full closures service (`/arcgis/.../DMR_Public_Health_Shellfish_Closures`) and ARCHIVE_BIOTOXIN | historical | Historical biotoxin closure polygons | **Token required**; metadata page returns 404. Request from DMR |
| Maine DMR biotoxin areas (`services1.arcgis.com/.../BTX_Areas/FeatureServer/126`) | static | The 6 Maine biotoxin management areas | Saved (simplified ~100 m) to `raw_data/closures/maine_dmr_btx_areas.geojson` |
| Record et al. 2022 (*Front. Mar. Sci.* 9:923738) | recent | Stakeholder-driven ML shellfish toxicity forecast, coastal Maine | Closest prior work; uses DMR toxicity data; must cite and compare |

**HABhub `area-closures` snapshot (2026-12-14):** 913 notice records (MA 633, ME 236, NH 44); organisms: *Alexandrium* 829, *Dinophysis* 10, Unknown 74. Caveats:
- **Openings mixed with closures**: records include both closure and opening notices (e.g. "PSP Opening …"), so they must be paired to get closure durations.
- **Test entries**: "Testy Open", "Testy 1" and "Zippy" must be dropped.
- **No ASP (*Pseudo-nitzschia*) records.**
- **Uneven coverage by year**: 254 records in 2019 and 253 in 2025, but only 5 in 2018.
- **Maine, 2019 onward**, notices per year: 88, 19, 12, 24, 15, 23, 54. The records cover **all 6 Maine biotoxin areas**:
  - 100-A: western Maine, NH border to about Pemaquid
  - 100-B: midcoast and Penobscot Bay
  - 64-A: Downeast
  - 64-B: far Downeast to the Canadian border
  - 164-A/B: offshore
- **Maine notice contents**: titles are just dates. Whether a notice is a closure, opening or change, and the closed extent (e.g. "Phippsburg to Pemaquid", species groups), are only in the linked DMR `.doc` notice. About 90% have a link, and these files are public on S3 and readable. Some `effectiveDate` values are wrong (a 04/21/20 notice is dated 2026-03-05), so dates must come from the title or the notice text.
- **Massachusetts notices** in HABhub: 2011–2026, growing-area level (e.g. N1–N14, OC2–OC6, Nauset), overlapping with the Mass.gov list.
- **New Hampshire**: 2019, 2022 and 2025 only.

**Bottom line on closures:** without any data request we can build a 2019–2025 Maine record and a 2011–2026 Massachusetts record of PSP (and some DSP) closures at management-area level. This needs: (1) parsing the Maine `.doc` notices for action, extent and species; (2) pairing closure and opening notices; (3) cross-checking against Mass.gov. **Still missing:** Maine 2017–2018, all ASP (domoic acid) closures, and toxicity values (µg STX eq) rather than closure decisions. These need a request to Maine DMR / MA DMF.

Other HABhub endpoints worth exploring: `stations`, `datasets`, `monitoring-systems`, `forecasting-systems`, `scores`. The site also advertises toxin monitoring time series.

---

### 4.1 Closure event table (built 2026-12-15)

Script: `data_prep/0.2-build_closure_events.py` (run from repo root; uses the saved HABhub snapshot, `--refresh` to re-fetch). It downloads the 305 unique linked notices to `raw_data/closures/notices/` (git-ignored cache), extracts text from `.doc`, `.docx` and PDF files, and writes to `processed_data/closures/`:
- `closure_events.csv`: one row per (harvest area, notice); 907 rows after dropping test records.
- `closure_notices.csv`: one row per notice, with date, toxin, action and the operative sentence.
- `closure_annual.csv`: per state × area × year × toxin: notices, tightening and relaxing counts, first tightening date, last relaxing date, window in days.

How it works:
- **Dates**: taken from the title (903) or notice text (4), not the API field.
- **Action classes**: tighten / relax / mixed / unknown.
  - Maine: every "this notice …" clause is classified (closes / expands closure / removes exception = tighten; repeals / reopens / reduces / creates exception = relax).
  - MA: classified from DMF wording ("closure of …" vs "… will be rescinded").
- **Result**: 480 relax, 358 tighten, 17 mixed, 52 unknown area-records.
- **Spot check**: about 24 of 26 random notices classified correctly.

Known gaps:
- 22 older MA PDFs return 404.
- Some Maine records have no linked file; these fall back to title keywords.
- **NH PDFs are scanned or forwarded emails** with no usable text, so NH is mostly unknown (OCR would be needed).
- Classification captures the *direction* of change, not the closed *extent*. Extent is in the legal text (e.g. "from Phippsburg to Pemaquid") and is not yet parsed.

First look (Maine, PSP, notices per biotoxin area per year):
- **2019 and 2025 were the most active years** (Area 100-A: 38 and 28 notices).
- 2020, 2021 and 2023 were quiet. This agrees with Ralston et al. (2026), who describe 2023 as minimal and 2024 as moderate.
- Maine issues **precautionary closures every year in late April or early May**, so the first-to-last window partly reflects routine policy. Tightening counts and (later) closed extent are better severity measures.
- **ASP**: a domoic-acid closure episode in Area 64-A (Downeast), July–October 2020 (5 tightening, 5 relaxing notices); a few ASP mentions in 2021 and 2025.
- Maine coverage for 2020 looks thin (1–3 notices per area) and may be a HABhub gap; check against DMR.

## 5. Proposed approach (for discussion)

1. **Report detection limits explicitly** and move from per-sample to **daily volume-pooled concentrations** (needs `ml_analyzed` per sample from the IFCB dashboard metadata).
2. **Thresholds per taxon, each with a citation**:
   - *Alexandrium*: presence / ~200–300 / ~1,000 cells/L (Keafer 2002; Ralston 2026; Bering 2025).
   - *Dinophysis*: GoM/DMR trigger if verified, otherwise data-driven upper percentiles; cite toxin-based regulation and Ayache 2023.
   - *Pseudo-nitzschia*: 2,000 / 15,000–20,000 cells/L (DMR large/small, RI action level).
   - *Karenia* and *Margalefidinium*: exploratory only, or ecological thresholds (~10⁵ cells/L).
3. **Restrict or stratify the domain**: report GoM-proper vs southern New England separately; flag sub-pixel embayment sites (Salt Pond etc.) and consider excluding them from satellite-based models.
4. **Independent validation**: clean HABhub closures (pair close/open, drop tests), add Mass.gov and Maine DMR records, then compare model risk per region and year with closure extent and duration, using Kleindinst-style levels.

## 6. Open items / to verify
- [ ] Download the Maine DMR Phyto Alert Diagram PDF manually (blocked to scripts with 403) and confirm the trigger levels.
- [ ] Get Keafer et al. 2002 and confirm the ~200 cells/L statement and context.
- [ ] Ask Maine DMR for biotoxin closure history 2017–2025 (PSP, ASP, DSP) and toxicity data; the archive GIS service needs a token.
- [x] Write `data_prep/0.2-build_closure_events.py`: notices → dated, toxin- and action-classified events + annual summary.
- [ ] Parse closed extent (place-name ranges, species groups) from Maine legal text → km of coastline closed per year (Kleindinst-style).
- [ ] OCR the NH notices (or request NH DES records); fetch the Mass.gov notice PDFs for the 22 missing MA files.
- [ ] Map IFCB stations to closure areas (Maine biotoxin areas / MA growing areas) and compare model risk with closure activity per area-year.
- [ ] Check whether the matched composite dataset has the same site dominance.
- [ ] Check IFCB classifier performance for *Alexandrium* at MVCO.
- [ ] Find NCCOS seasonal forecast outcomes for 2023–2025.

## Sources
- Kleindinst et al. 2014, https://www2.whoi.edu/staff/dmcgillicuddy/wp-content/uploads/sites/73/2017/06/1-s2.0-S0967064513001252-main.pdf
- Anderson et al. 2014, HAB Index, https://pmc.ncbi.nlm.nih.gov/articles/PMC4058790
- Ralston et al. 2026, *Harmful Algae* 103245, doi:10.1016/j.hal.2026.103245, https://pmc.ncbi.nlm.nih.gov/articles/PMC13760190/
- Puget Sound *Alexandrium* cells vs toxicity, https://aem.asm.org/content/76/14/4647
- MWRA contingency reports, https://www.mwra.com/media/file/2023q2cpqamb.pdf
- Bering/Chukchi OLCI *A. catenella* 2025, https://pmc.ncbi.nlm.nih.gov/articles/PMC12019858/
- Maine DMR Phyto Alert Diagram (2022), https://www.maine.gov/dmr/sites/maine.gov.dmr/files/inline-files/Phyto%20Alert%20Diagram_0.pdf
- Maine DMR biotoxins, https://www.maine.gov/dmr/fisheries/shellfish/programs/biotoxins-in-maine
- *D. norvegica* DTX1 in GoM (Toxins 2020), https://pmc.ncbi.nlm.nih.gov/articles/PMC7551465/
- Ayache et al. 2023, *J. Phycol.*, https://onlinelibrary.wiley.com/doi/10.1111/jpy.13331
- *Dinophysis* early warning (Toxins 2024), https://doi.org/10.3390/toxins16050204
- *Pseudo-nitzschia* GoM diversity/toxicity, https://pmc.ncbi.nlm.nih.gov/articles/PMC4133141/
- Clark et al. 2019, PN bloom dynamics in GoM, https://www2.whoi.edu/staff/dmcgillicuddy/wp-content/uploads/sites/73/2019/08/clark_et_al_2019.pdf
- URI (RI 20,000 cells/L), https://digitalcommons.uri.edu/cgi/viewcontent.cgi?article=1244&context=cmb_facpubs
- FWC red tide status key, https://myfwc.com/research/red-tide/statewide/
- Wolny et al. 2024 *Karenia* mid-Atlantic, https://ooifb.org/wp-content/uploads/2024/10/Wolny-et-al-2024-Karenia.pdf
- Maine DMR *K. mikimotoi* update (2026), https://www.maine.gov/dmr/news/wed-09232026-1200-dmr-updates-karenia-mikimotoi-bloom
- WHOI Northeast HAB, https://northeasthab.whoi.edu/ (species pages, PSP closure maps, forecasts)
- HABhub API, https://habhub-api.whoi.edu/api/v1/
- Mass.gov PSP notices, https://www.mass.gov/lists/psp-notices
- Maine DMR closure map, https://www.maine.gov/dmr/fisheries/shellfish/shellfish-closures-and-aquaculture-leases-map
