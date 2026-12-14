# Reviewer comments: discussion and position

Manuscript: *HybridHAB detection* (submitted to Remote Sensing of Environment, decision: major revision / R3 reject)
Original reviewer reports: `Preprint/RSE-D-26-03740-reviews.pdf` (kept out of the public repo).
Last updated: 2026-12-14

This document summarises each reviewer's points in our own words, records the evidence we found, and states the position we intend to take. Actions live in [revision_plan.md](revision_plan.md); IDs below (e.g. `R2-M1`) are used there.

---

## 1. Summary of the three reviews

| Reviewer | Tone | Recommendation | Core concern |
|---|---|---|---|
| R1 | Positive | Minor/moderate revision | Interpretation of indices, AC choice, surface-only ROMS, context of GoM HAB forecasting, IFCB provenance |
| R2 | Constructive, rigorous | Major revision | Evaluation design (leakage), sample-count inconsistencies, reproducibility, over-interpretation of ROMS / AC / operational claims |
| R3 | Negative | Reject | The premise: target taxa (esp. *Alexandrium*) are not optically detectable at relevant densities; IFCB too sparse; no state PSP/cell validation |

R2 and R3 converge on one message: **the paper currently claims more than the analysis shows.** R2 says it statistically (leakage, location/season encoding), R3 says it biologically (optics cannot see these cells). Both are addressed by the same core changes: honest reframing plus a stricter evaluation.

---

## 2. Reviewer 3: detailed discussion

### R3-1: *Alexandrium* is below OLCI detection except in rare red-water events
**Their point:** *Alexandrium* only becomes visible at roughly >10⁴ cells/L; the satellite-visible red tide in the GoM was a one-off.

**Evidence:**
- Li, Stumpf, McGillicuddy & He (2020, *Harmful Algae* 99:101927) document the only satellite-visible *A. catenella* red tide in the GoM, at 10⁵–10⁶ cells/L. **The event was July 2009, not 2016** as R3 states. The same paper notes typical bloom levels correspond to chl-a < 1 µg/L, barely resolvable against the coastal background.
- Bering/Chukchi Sea study (2025, *J. Environ. Manage.*, PMC12019858): OLCI FLH/GLH/BLH indices correlate with *A. catenella* abundance (45 matchups, 2022), but densities there are far higher than typical GoM levels, and OLCI could not separate the *Alexandrium* bloom from a later diatom bloom.
- Chesapeake Bay (Frontiers Mar. Sci. 2020, 10.3389/fmars.2020.00337): dinoflagellate blooms detectable but not separable by taxon; recommend combining imagery with ecological context.
- UMaine Satellite Oceanography Lab (NASA project) states *Alexandrium* is harmful at concentrations too low for current remote sensing.
- **Our own data:** in the raw HABHub IFCB export, nonzero *A. catenella* values have a 5th percentile of 230, median of 630 cells/L. A single imaged cell is ~200–500 cells/L, i.e. **one cell already exceeds both our warning (100) and closure (300) thresholds.**

**Position:** R3 is correct that *Alexandrium* is not *directly* optically detectable at our thresholds. We concede this. Any skill from OLCI features for *Alexandrium* must come from correlated context (water mass, season, co-occurring phytoplankton, turbidity). The paper must say so and stop using "detection" for this taxon.

### R3-2: C-HARM analogy does not transfer to the GoM
**Position:** Partly disagree. C-HARM itself is a habitat-probability model (ROMS + satellite → probability of *Pseudo-nitzschia*/domoic acid), not optical detection of PN cells. Our approach is the same class of model. The analogy holds **if we frame our output as hybrid risk/habitat identification**, not detection. This reframing is the central change of the revision.

### R3-3: IFCB observations vary in space/time; cannot be sole training/validation data
**Position:** Partly agree. IFCB is fixed-station heavy (spatial extrapolation is not tested beyond station locations), the sampled volume is small (~5 mL/sample, to verify), and counts are estimates from automated classification. Mitigations: aggregation with explicit detection limits, grouped spatiotemporal CV (also R2-M1), and an independent validation source (R3-4). We will not claim spatial coverage beyond what the stations support.

### R3-4: No state *Alexandrium* cell or PSP toxicity data used; "the model can be everywhere"
**Position:** Agree; this is a fair gap. Plan: obtain Maine DMR / MA DMF / NH DES shellfish toxicity (PSP closures) for 2017–2025 and test whether model risk aggregated per region/year tracks closure extent. Kleindinst et al. (2014, DSR-II 103:277–287) give an established severity scale (see §4). "Everywhere" also asks us to show prediction maps and quantify false-positive spatial extent.

### R3-5: PN and *Dinophysis* lack cysts; PN species not separable by satellite; IFCB counts are estimates
**Position:**
- Cyst biology explains *Alexandrium* interannual dynamics; it does not by itself preclude a statistical habitat model for non-cyst taxa. We will say this politely.
- Agree PN species (and toxicity) cannot be separated by satellite **or** by IFCB at genus level; we will state this as a limitation and frame PN as genus-level risk.
- The "fluorescent signatures by sub-genus" statement is unclear; we will not argue it, but note that we make no species-level optical claim.

### R3 overall
R3's rejection is about framing and validation, not about errors in the pipeline. If the revised paper (a) explicitly concedes direct optical non-detectability, (b) reframes to hybrid risk identification, (c) adds independent PSP/closure validation, and (d) shows honest spatiotemporal generalisation, most of R3's concerns are answered even if R3 is not fully persuaded.

---

## 3. Reviewer 2: key points and position

| ID | Point | Position |
|---|---|---|
| R2-M1 | Random 80:20 splits leak via station/time/scene dependence; spatial CV ignores temporal dependence | **Agree. Highest priority.** Add leave-one-year-out, leave-one-station-out, and grouped spatiotemporal CV (group by scene/date + block). Make these the headline results. |
| R2-M2 | 9,283 vs 15,601 sample counts inconsistent (Fig. A.2) | Agree; build a sample-accounting table per taxon (raw → aggregated → matched → pos/neg). |
| R2-M3 | Daily 95th percentile and 3-day matching window need justification | Agree; report actual Δt distribution, test same-day / ±1 day windows and median/max aggregation. |
| R2-M4 | Missing RF hyperparameters, threshold, tuning, seeds, NaN handling; feature list inconsistencies (3-day lags, roms_Uwind, CI, NDWI) | Agree; full methods table + feature list in appendix; reconcile code vs text. |
| R2-M5 | ROMS gain may encode location/season | **Agree, important.** Add lat/lon/day-of-year baselines and test whether ROMS gain survives independent-year/station CV. |
| R2-M6 | Classification skill ≠ AC accuracy; AOT550=0.1 needs justification; C2RCC description contradictory | Agree; limit AC conclusions to downstream skill; AOT sensitivity; fix C2RCC text. |
| R2-M7 | Inconsistent improvement numbers (absolute vs relative); source of 0.638 | Agree; one convention (absolute ΔF1 + relative %), regenerate all numbers from one script. |
| R2-M8 | Operational / near-real-time claims too strong | Agree; reframe as retrospective/contemporaneous risk identification; ~40% no matchup stated up front. |
| R2-m1…m16 | GoMOFS extent typo, pixel relocation rule, F1 definition, precision/specificity/confusion matrices, per-taxon PR-AUC and prevalence, coastal vs open sample sizes, Fig. 3 counts, processor versions, band list, index edge cases (1e-10 denominator), multicollinearity and permutation importance, italics/terminology, language editing | Agree with all; mechanical fixes tracked in the plan. |

---

## 4. Reviewer 1: key points and position

| ID | Point | Position |
|---|---|---|
| R1-1 | Discuss which indices are strongest predictors per taxon | Agree; per-taxon permutation importance / SHAP (with grouped correlated features, see R2-m13). |
| R1-2 | Why ACOLITE outperforms; how widely used | Agree; discuss (dark-spectrum fitting, coastal adjacency) within the R2-M6 caveat. |
| R1-3 | Only surface GoMOFS fields used | Agree as limitation; consider adding mixed-layer depth / subsurface T,S if feasible on HPC. |
| R1-4 | Relate to existing GoM seasonal *Alexandrium* forecast | Agree; position as a complementary near-real-time risk layer to the cyst-based seasonal forecast (Anderson/McGillicuddy, NCCOS). |
| R1-5 | IFCB data provenance | Agree; describe HABHub, operators, station types (fixed vs ship), acknowledgments. |

---

## 5. Grounding the thresholds: Kleindinst et al. (2014)

Kleindinst, Anderson, McGillicuddy, Stumpf et al. (2014), *Deep-Sea Res. II* 103:277–287, "Categorizing the severity of PSP outbreaks in the Gulf of Maine for forecasting and management".

- Data: 34 years (1978–2011) of PSP shellfish-closure maps for Maine, New Hampshire and Massachusetts. Closure at the quarantine level of **80 µg STX eq / 100 g** shellfish meat (mainly *Mytilus edulis*).
- Metric: total km of coastline closed per year (range 14 km in 1996 to 537 km in 2005).
- Levels (200 km bins):
  - **Level 1: Limited**, 0–200 km closed (11 years)
  - **Level 2: Moderate**, 201–400 km closed (17 years)
  - **Level 3: Extensive**, 401–600 km closed (6 years)
- Companion paper: Anderson et al. (2014, DSR-II 103:264–276) "HAB Index" for E/W Maine from DMR toxicity data.

**Implication for us:** Kleindinst is an **annual, regional, toxicity-based** severity scale. It cannot directly set a per-sample cell-density threshold. It can be used as:
1. An **independent validation target**: aggregate model risk per year/region for 2017–2025 and compare with each year's severity level (requires closure data beyond 2011: state agencies, NCCOS annual forecast verification).
2. A **framing device** for risk classes (low/moderate/high), consistent with how GoM managers already communicate.

Cell-density thresholds still need their own grounding (state action levels, published cell–toxicity relationships) and must respect IFCB detection limits (§2, R3-1). See the revision plan, Workstream B.

---

## 6. Overall strategy

1. **Reframe**: "multi-taxon HAB detection" → "hybrid (satellite + ocean model) HAB risk identification". Detection language reserved for cases with direct optical support (none of our targets at our thresholds).
2. **Concede** the biological/optical limits clearly in the Introduction and Discussion, with the literature above.
3. **Re-evaluate** with leakage-free validation (year/station/scene groups) and simple baselines; report whatever results come out, including drops.
4. **Validate independently** against state PSP closures / Kleindinst severity levels where possible.
5. **Re-ground thresholds** per taxon, respecting IFCB detection limits; consider demoting *Alexandrium* to exploratory if it does not survive.
6. Prepare both a **brief** and a **point-by-point comprehensive** response letter.

## References (to verify before citing)
- Li, Y., Stumpf, R.P., McGillicuddy, D.J., He, R. (2020). Dynamics of an intense *Alexandrium catenella* red tide in the Gulf of Maine: satellite observations and numerical modeling. *Harmful Algae* 99, 101927. https://pmc.ncbi.nlm.nih.gov/articles/PMC7680504/
- Kleindinst, J.L. et al. (2014). Categorizing the severity of paralytic shellfish poisoning outbreaks in the Gulf of Maine for forecasting and management. *Deep-Sea Res. II* 103, 277–287. doi:10.1016/j.dsr2.2013.03.027
- Anderson, D.M. et al. (2014). Understanding interannual, decadal level variability in PSP toxicity in the Gulf of Maine: the HAB Index. *Deep-Sea Res. II* 103, 264–276. https://pmc.ncbi.nlm.nih.gov/articles/PMC4058790/
- Application of dinoflagellate-specific satellite models to aid *Alexandrium catenella* bloom monitoring in the Bering and Chukchi seas (2025). *J. Environ. Manage.* https://pmc.ncbi.nlm.nih.gov/articles/PMC12019858/
- Chesapeake Bay dinoflagellate remote sensing (2020). *Front. Mar. Sci.* https://www.frontiersin.org/articles/10.3389/fmars.2020.00337/full
- To check: Shang et al. (2014) and Tao et al. (2015) on diatom vs dinoflagellate discrimination in the East China Sea; C-HARM (Anderson et al. 2016); Ralston et al. review of HAB modelling; HABON-NE (WHOI/NOAA).
