# Revision plan (RSE-D-26-03740)

Companion to [reviewer_comments_discussion.md](reviewer_comments_discussion.md). Reviewer IDs (`R1-x`, `R2-Mx` major, `R2-mx` minor, `R3-x`) refer to that document.
Last updated: 2026-12-14

Status keys: `[ ]` todo · `[~]` in progress · `[x]` done

---

## Guiding decisions (agreed)
- Reframe from **detection** to **hybrid HAB risk identification** (satellite + ocean model).
- Re-ground species thresholds with scientific and data-based justification (incl. IFCB detection limits, Kleindinst et al. 2014).
- Discuss limitations and unstudied aspects honestly.
- Do the needed EDA first, then re-run model evaluation with leakage-free validation.
- Produce a **brief** and a **comprehensive** response to reviewers.

---

## Workstream A: EDA and data accounting (do first)
- [ ] A1. Sample-accounting table per taxon: raw IFCB rows → daily aggregated → with satellite matchup (per AC) → positives/negatives at each threshold (R2-M2, R2-m9).
- [ ] A2. Reconcile 9,283 vs 15,601 and fix Fig. A.2 (R2-M2).
- [ ] A3. IFCB detection limits: derive per-sample single-cell equivalent (cells/L) from the data/`ml_analyzed`; distribution per station. First pass on raw export: nonzero *A. catenella* p05 = 230, median = 630 cells/L, so 1 cell > both current thresholds (R3-1, R3-3).
- [ ] A4. Check *Alexandrium* nonzero rate (~16% of raw samples) for plausibility / classifier false positives; compare with known bloom seasons.
- [ ] A5. Satellite–IFCB time-difference distribution (Δt) and number of reused scenes across samples (R2-M3, R2-M1).
- [ ] A6. Station/season structure: samples per station, fixed vs ship, per year, per month; bloom prevalence per group (R2-m7, R2-m8).
- [ ] A7. Pixel relocation: number of relocated records and distance distribution; define objective rule (R2-m2).
- [ ] A8. Index edge cases: zero/negative/extreme values, 1e-10 denominators (R2-m12).
- [ ] A9. Correlation structure among predictors (OC indices, ROMS) for importance interpretation (R2-m13).

## Workstream B: threshold re-grounding
Findings so far: [thresholds_and_closures.md](thresholds_and_closures.md)
- [x] B1. Read Kleindinst et al. (2014) and Anderson et al. (2014) HAB Index; summarised.
- [~] B2. Collect per-taxon regulatory/literature thresholds with citations (first pass done; verify Maine DMR alert diagram and Keafer 2002). Replace "literature-grounded" docstring claims with actual references.
- [ ] B2a. Stratify by region: GoM proper vs southern New England; flag sub-pixel embayment sites (Salt Pond etc.), which dominate *Alexandrium* positives in the raw data.
- [ ] B2b. Pull `ml_analyzed` per sample from the IFCB dashboard metadata to compute volume-pooled daily concentrations.
- [ ] B3. Make thresholds compatible with IFCB detection limit (A3): options are (a) presence/absence for *Alexandrium*, (b) multi-sample daily aggregation (cells per summed volume), (c) higher thresholds.
- [ ] B4. Decide aggregation method (95th pct vs median vs volume-weighted daily mean) with sensitivity (R2-M3).
- [ ] B5. Define risk classes (e.g. low/moderate/high) aligned with Kleindinst levels and how managers communicate.
- [ ] B6. Update `SPECIES_THRESHOLDS` in all four scripts (single shared config instead of duplicated dicts):
  `scripts/hybrid_ml/C1.0-…classify.py`, `C2.0-…blockspatial_cv_classify.py`, `C2.1-…quadtree_spatial_cv_classify.py`, `R1.0-…regressors.py`.

## Workstream C: evaluation redesign (core of R2)
- [ ] C1. Grouped CV: leave-one-year-out, leave-one-station-out, and grouped spatiotemporal blocks (group by scene/date to stop scene reuse) (R2-M1).
- [ ] C2. Baselines: lat/lon/day-of-year (and station ID) models; climatology/persistence baseline (R2-M5).
- [ ] C3. Test whether ROMS gain persists under C1 vs baselines (R2-M5).
- [ ] C4. Matching window sensitivity: same day, ±1 day, ±3 days (R2-M3).
- [ ] C5. Report per taxon: precision, recall, F1 (positive class), specificity, confusion matrices, PR-AUC with prevalence baseline (R2-m3, m4, m5, m7). Rename "macro F1" → "taxon-averaged F1".
- [ ] C6. Coastal vs open: report n and prevalence per group before comparing (R2-m8).
- [ ] C7. Feature importance per taxon (permutation with grouped correlated features and/or SHAP) (R1-1, R2-m13).
- [ ] C8. Document RF hyperparameters, tuning, probability threshold, seeds, NaN handling; reconcile feature list (3-day lags, `roms_Uwind`, CI, NDWI) (R2-M4).
- [ ] C9. One script generates all reported numbers; single convention for improvements (absolute ΔF1 and relative %); trace 0.638 (R2-M7).
- [ ] C10. Exploratory: subsurface / MLD GoMOFS fields if feasible on HPC (R1-3).

## Workstream D: independent validation (R3-4)
- [x] D0. HABhub `area-closures` snapshot saved; `data_prep/0.2-build_closure_events.py` builds dated, classified closure events and an annual summary (ME 2019–2025, MA 2011–2026; NH needs OCR). See [thresholds_and_closures.md §4.1](thresholds_and_closures.md).
- [ ] D0a. Parse closed extent from Maine notices → km closed per year; map IFCB stations to closure areas.
- [ ] D1. Request/obtain PSP toxicity & closure data 2017–2025: Maine DMR, MA DMF, NH DES; state *Alexandrium* cell counts if available.
- [ ] D1a. Cite and compare with Record et al. (2022) Maine shellfish toxicity forecast and Ralston et al. (2026).
- [ ] D2. Obtain annual severity outcomes post-2011 (NCCOS GoM *Alexandrium* forecast verification) to extend Kleindinst levels.
- [ ] D3. Aggregate model risk by region/year; compare with closures and severity level.
- [ ] D4. Prediction maps over the domain to address "the model can be everywhere"; quantify spatial false-positive extent.

## Workstream E: atmospheric correction (R2-M6, R1-2)
- [ ] E1. Restrict AC conclusions to downstream predictive skill; no claim of Rrs accuracy without in situ radiometry.
- [ ] E2. AOT550 = 0.1 justification + sensitivity run.
- [ ] E3. Fix C2RCC description (coastal vs open-ocean contradiction).
- [ ] E4. Report processor versions/configs (ACOLITE, SNAP/C2RCC, OC-SAC) (R2-m10); list the nine OLCI bands (R2-m11).
- [ ] E5. Discuss why ACOLITE may perform best (R1-2).

## Workstream F: manuscript rewrite
- [ ] F1. Title/abstract/intro: reframe to hybrid risk identification; remove operational/near-real-time overclaims (R2-M8, R3-2).
- [ ] F2. Intro: state of GoM HAB observing and forecasting (seasonal cyst-based *Alexandrium* forecast, HABON-NE, IFCB network); our role as a complementary near-real-time layer (R1-4).
- [ ] F3. Explicit paragraph on optical detectability per taxon with literature (Li et al. 2020 [2009 event], Bering 2025, Chesapeake 2020) (R3-1).
- [ ] F4. IFCB provenance & limitations (HABHub, operators, volume, classification uncertainty, fixed vs ship) (R1-5, R3-3).
- [ ] F5. **Limitations section**: optical non-detectability of target taxa at threshold densities; IFCB detection limit & sparsity; genus-level PN (no toxicity/species); surface-only ROMS; no in situ radiometry; ~40% no matchup (clouds); no forecasting experiment; spatial generalisation only between stations; state data coverage.
- [ ] F6. If *Alexandrium* fails C1/D3, demote to exploratory/appendix.
- [ ] F7. Minor fixes: GoMOFS extent coordinates (R2-m1), italics & taxonomy formatting (R2-m14), terminology consistency (R2-m15), language editing (R2-m16).
- [ ] F8. Update README "detection" wording to match the paper once settled.

## Workstream G: response to reviewers
- [ ] G1. Brief response (cover letter summary): main changes in ~1 page.
- [ ] G2. Comprehensive point-by-point response for R1, R2, R3 with line references.
- [ ] G3. R3: respectful correction (Li et al. event = 2009), clear concessions, show added validation.

---

## Suggested order
1. A (EDA) → 2. B (thresholds) → 3. C (evaluation) and D1 data request in parallel (state data can take weeks) → 4. E → 5. F → 6. G.

## Where things live
- Code and small processed data: this repo.
- Large data (S3 scenes, ROMS, full outputs): HPC.
- Manuscript, figures drafts, reviewer reports: `Preprint/` (local, not pushed to public GitHub).
