# AlzTrack — Research Audit and Two-Day Plan

**Auditor role:** research mentor / code auditor. The first pass was read-only. The follow-up pass (this revision) **implemented the code fixes** listed in §2 and §5, with tests, and did **not** retrain or rescore any model; every fix is marked **FIXED** with what was run. Nothing was committed, and no participant-level data was printed or uploaded.

**Evidence labels used throughout**

- **VERIFIED** — I ran a command and saw the result.
- **READ** — I read the file/page but did not execute the claim.
- **UNKNOWN** — not established from the repository or the papers.

**Data-handling note.** ADNI and OASIS-2 are restricted. This audit uses aggregate counts only. No participant-level rows, IDs, scan files, or images are reproduced here, and nothing was uploaded anywhere.

---

# Step 1 — Inventory

## 1.1 What I read

### Project documentation

| File | What I read | Label |
|---|---|---|
| `01_PROJECT_STRUCTURE.md` | Full document: stack, repository layout, `ml/`→`backend/` contract, env vars, testing expectations | READ |
| `02_DATA_PIPELINE_AND_MODEL_TRAINING.md` | Only the stage-model results line (line 209) and searched claims; not read end to end | READ (partial) |
| `03_EXECUTION_PLAN.md` | Full document: phases, status, running total | READ |
| `README.md` (root) | Full setup/import guide | READ |
| `ml/README.md` | Full ML pipeline README | READ |
| `.env.example` | Full | READ |
| `docker-compose.yml` | Full | READ |
| `base_papers&proposal/AlzTrack_Fyp_Project_Proposal.pdf` | pp. 1–4 plus targeted searches (base-paper framing, objectives, risks) | READ |
| `base_papers&proposal/pdig.0001409.pdf` (Ghiasi et al. 2026) | Full article, pp. 1–25: abstract, methods, split, Table 2, results/discussion, SHAP, sex-stratified analysis, limitations, references | READ |
| `base_papers&proposal/s41598-021-01681-w.pdf` (Yagis et al. 2021) | Full article text, pp. 1–10: abstract, leak definitions, datasets, Tables 1–5, results/discussion, methods; reference list pp. 11–13 not read line by line | READ |
| `base_papers&proposal/2020.09.01.20185959.full.pdf` (Ansart et al., Med Image Anal 2021) | Full main text, pp. 1–20: abstract, selection, methods, results, Tables 1–2, discussion, conclusion; reference list/appendices pp. 21–57 not read line by line | READ |

### ML source

| File | What I read | Label |
|---|---|---|
| `ml/src/agreement.py` | Full | READ |
| `ml/src/overlay.py` | Full | READ |
| `ml/src/extraction.py` | Full | READ |
| `ml/src/validation.py` | Full | READ |
| `ml/src/train_survival.py` | Full enough to read `build_survival_table`, `assign_split`, `model_zoo`, `evaluate`, `cv_compare`, `main` | READ |
| `ml/src/splitting.py` | Full | READ |
| `ml/src/features.py` | Full | READ |
| `ml/src/labeling.py` | Full | READ |
| `ml/src/progression.py` | Full | READ |

### Backend

| File | What I read | Label |
|---|---|---|
| `backend/app/services/scoring.py` | Full | READ |
| `backend/app/services/extraction.py` | Full extraction path (`prepare_volume` → FastSurfer → volumes/overlay) | READ |
| `backend/requirements.txt`, `backend/alembic.ini`, `backend/pytest.ini` | Full | READ |

### Notebooks (all 16, code + markdown + stored outputs)

All 16 notebooks were flattened to text (code, markdown and printed output) and read end to end: `01`–`16`, including the thin wrappers `12`–`16`. Findings that changed the audit are in §1.4.

| Notebook | Key content read | Label |
|---|---|---|
| `01_eda_oasis2` | 371 rows / 150 subjects; age 60–98; 19 SES + 2 MMSE gaps | READ |
| `02_eda_adni` | 14,370 clean rows / 4,353 subjects; age 50–104 union → 50–104 | READ |
| `03_labeling_oasis2` | 221 pairs / 149 subjects; 37 conversions (16.7%); CDR dropped | READ |
| `04_labeling_adni` | `make_pairs` baseline rule; 10,007 pairs / 2,257 subjects; leak drops | READ |
| `05_features_adni` | 4,435 / 1,239 after filters; protocol missingness 74.4 pp (ADNI2 100%) | READ |
| `06_features_oasis2` | 7 / 9 / 10-feature variants, 100% retention, identical rows | READ |
| `07_splitting` | ADNI 3,547/888; OASIS 5-fold CV, 7–8 conversions/fold; fold file | READ |
| `08_baseline_oasis2` | 18 configs; SVC 70.8 (CI 59.8–79.9); 2/21 paired CIs exclude 0 | READ |
| `09_fusion_model` | Test AUC 82.5; prospective 66.1; 16.3-pt follow-up gap; SHAP | READ |
| `10_cross_sectional_model` | 67.6 / 67.0 / 84.9; XGBoost by 0.1 pp; MCI sweep; SHAP | READ |
| `11_adas_faq_cdrsb` | ADAS13/FAQ/CDRSB absent from the lite export; check blocked | READ |
| `12_leakage_demo` | Random 0.839 vs group 0.789; shuffled 0.514; CDR leak 0.951 | READ |
| `13_ablation_calibration` | Rung 3 GBM 0.611 (ns); rung 4 0.785; Brier 0.154→0.124 | READ |
| `14_extraction_audit` | FastSurfer command construction only | READ |
| `15_survival_model` | `fast=True`; CDR 0 subgroup C 0.682, MCI 0.806 | READ |
| `16_freeze_models_colab` | Colab twin of `freeze_models.py`; ranges + smoke test | READ |

### Tests and reports

| File | What I read | Label |
|---|---|---|
| `ml/tests/test_agreement.py` | Full | READ |
| `ml/reports/cross_sectional_test_metrics.csv` | Full | READ |
| `ml/reports/cross_sectional_confusion_matrix.csv` | Full | READ |
| `ml/reports/cross_sectional_per_class_recall.csv` | Full | READ |
| `ml/reports/survival_test_results.csv` | Full | READ |
| `ml/reports/survival_cv_summary.csv` | Full | READ |
| `ml/reports/fusion_adni_operating_point.csv` | Full | READ |
| `ml/reports/fusion_adni_test_metrics.csv` | Full | READ |
| `ml/reports/baseline_oasis2_summary_metrics.csv` | Full | READ |
| `ml/reports/baseline_oasis2_pooled_oof_metrics.csv` | Full | READ |
| `ml/reports/ablation_ladder.csv` | Full | READ |
| `ml/reports/leakage_demo.csv` | Full | READ |
| `ml/reports/icv_sensitivity_cross.csv` | Full | READ |
| `ml/reports/icv_sensitivity_survival.csv` | Full | READ |
| `ml/reports/structure_offsets_cross.csv` | Full | READ |
| `ml/reports/structure_offsets_survival.csv` | Full | READ |
| `ml/reports/extraction_results.csv` | Full | READ |
| `ml/reports/stage_v4_experiment.csv` | Full | READ |
| `ml/reports/brief_number_audit.tsv` | Full | READ |

### Data tables (aggregate queries only)

I queried `ml/data/interim/adni_clean.csv`, `ml/data/interim/adni_pairs.csv`, `ml/data/processed/adni_features.csv`, `adni_test.csv`, `adni_train_val.csv`, `adni_cross_sectional_*.csv`, and `ml/reports/survival_table.csv` with aggregate `groupby`/`nunique` counts. No rows or IDs are printed here.

### Frontend

Only `frontend/package.json` was read. The React pages were not audited.

## 1.2 What is missing or was not read

- **Full `02_DATA_PIPELINE_AND_MODEL_TRAINING.md`** — only line 209 and targeted sections. The complete feature-availability audit, Sections 8.2b/11.1/11.3, was not read line by line.
- **Backend routers, DB models, schemas, worker tasks, migrations.** Only the service modules were read. The API contract and worker lifecycle were not audited end to end.
- **`02_DATA_PIPELINE…` §§8.2b, 11.1, 11.3** were still not read line by line.
- **Frontend source.** No page/component review.
- **Base-paper reference lists and appendices.** All three main texts were read in full (Ghiasi 25/25 pp; Yagis pp. 1–10; Ansart pp. 1–20). Reference lists (Yagis pp. 11–13; Ansart pp. 21–57) and Ansart's appendices were not read line by line, and I did not re-check every cited paper.
- **Proposal references.** The bibliography was not checked against the cited papers.
- **`ml/reports/AlzTrack_Simplified_Results_Report.pdf` pages.** Only the cover was visually checked in earlier work; the 29 content pages were not re-inspected here.
- **No FreeSurfer `recon-all` outputs** exist on this machine, so no FastSurfer-vs-FreeSurfer agreement result exists yet. `agreement.py main()` is fixed and now runs; the paired data is the Monday lab-PC step (§2.9).
- **No `test_features.py`**, no Dockerfiles (documented as not written), no external validation of the shipped ADNI models on OASIS-2.
- **No formal sprint log or defence date**; sprint dates in `03_EXECUTION_PLAN.md` are an assumption reconstructed from file timestamps (Assumption A1).
- **`base_papers&proposal/` is untracked in git** (`git status` shows it as `??`), so the proposal and the three reference PDFs are on this machine but not in the GitHub repository. If the examiners need the proposal in the repo, add it deliberately (check the publisher's redistribution terms first).

## 1.3 What the full-text read changed

These are the corrections made after reading all three main texts, and the claims that no longer hold in their earlier form:

- **Ghiasi Table 2 is on p. 13, not p. 12.** The old citation pointed at the page where Table 2 is introduced, not the table itself. All Table 2 citations now say p. 13.
- **The test set is exactly 30 subjects / 76 visits, not "~75 visits (estimated)".** p. 21 gives 15 female + 15 male subjects and 35 + 41 visits. The comparison table and the "larger test set" strength now use 76.
- **"3-class visit-level dementia-status classification" was too imprecise.** The unit is a visit, but the label is the subject's retrospective `Group` (the 37 visits of 14 converters, including pre-diagnosis visits). The audit now states that explicitly; it is not a per-visit prospective conversion label.
- **Ghiasi already reports SHAP and sex-stratified performance.** The audit already called methodological novelty low, but the full text shows the base paper itself reports SHAP (pp. 18–20) and a sex-stratified analysis (p. 21, Table 3), not just unrelated prior work. "Explainable" and "fairness-aware" are therefore not differentiators by themselves.
- **Ghiasi explicitly names ADNI/AIBL external validation as future work (p. 22).** This lowers RQ3's novelty from **Moderate** to **Low–moderate**: applying the protocol to ADNI is an expected extension, not a novel direction on its own.
- **Yagis is broader than the earlier two-number summary.** The full text adds PPMI and Versilia (48% and 55% inflation), 200 OASIS-200 + 200 ADNI + 200 PPMI + 34 Versilia subjects (plus the OASIS-34 subsets), nested 10-fold CV, and no held-out test. It remains **NOT COMPARABLE** to AlzTrack because it is AD vs HC, not MCI→AD conversion.
- **Ansart's counts need four numbers, not two.** 172 articles were identified, 111 were fully read, 234 experiments were extracted, and 120 experiments entered the performance model. The earlier "172 articles / 234 experiments" conflated the screened and analysed sets. The audit now separates them.
- **Nothing previously confirmed is reversed.** The ADNI2 pairing loss, overlay L/R swap, `agreement.py` NameError, one-sided volume path, age-policy mismatch, `fast=True` caveat, number mismatches and proposal misdescription all still stand. The full read sharpens the base-paper critique and lowers one novelty claim; it does not rescue the proposal's "MCI-to-Alzheimer's conversion prediction" framing.

## 1.4 What reading all 16 notebooks changed

These are new findings or corrections produced by the full notebook read. Items that were already confirmed are not repeated.

- **The OASIS-2 evaluation protocol has no held-out test set.** RQ3 and the old execution plan said "test 30 subjects / 46 pairs". Notebook 07 uses group-aware **5-fold CV** over all 149 subjects (`oasis2_cv.csv`), and each fold holds 44–45 pairs with **7–8 conversions**. The old 46-pair holdout no longer exists; any sentence quoting it is stale.
- **The corrected ADNI baseline rule recovers far more than ADNI2.** Measured read-only on `adni_clean.csv`: first-visit-with-complete-baseline gives **6,765 usable pairs / 2,004 subjects** vs 4,448 / 1,239 under the old rule. ADNI2 returns (1,839 rows / 635 subjects) **and ADNIGO appears for the first time** (447 rows / 116 subjects) — the old audit's protocol table listed only ADNI1/3/4 because ADNIGO had no pairs with a usable baseline.
- **Age is a proxy for protocol, quantitatively.** Notebook 05: volumetric missingness spread is 22.3 pp by age bucket but **74.4 pp by `ORIGPROT`** (ADNI2 100% missing, ADNI1 25.6%, ADNI3 34.0%, ADNI4 64.8%). The write-up limitation is "coverage varies by ADNI phase", not "by age".
- **The OASIS baseline's selected configuration is not demonstrably better than the 7-feature baseline.** Notebook 08: SVC 70.8% (95% CI 59.8–79.9) with eTIV/ASF vs 70.2% baseline; over 21 paired subject-level bootstrap comparisons, **2 intervals exclude zero** (one up, one down) where ~1.1 is expected by chance. Report the absence of evidence, not a feature-set win.
- **The fusion model's headline is mostly follow-up information.** Notebook 09: full model test AUC 82.5% vs **66.1%** for baseline-only features — 16.3 points come from deltas/rates/interval. Notebook 13 agrees: the prospective rung (baseline volumes, 7 features) is GBM 0.611, not significantly better than demographics (0.590). This is the single most important framing sentence for the paper.
- **The stage model ships XGBoost on a 0.1 pp CV margin.** Notebook 10: XGBoost 83.3 vs LightGBM 83.2, no paired test, selection by CV rank alone. Defensible, but it must be described as a tie broken by rank, not as evidence XGBoost is better.
- **`ADAS13` / `FAQ` / `CDRSB` are not in `ADNIMERGE_lite.csv`.** Notebook 11 cannot run its coverage or CDRSB-leakage check. The "richer MCI features" follow-up is blocked by the export, not by modelling choice — re-export before promising it.
- **192 duplicate `RID`/`EXAMDATE_x` rows survive cleaning** (dedup was on `RID`+`VISCODE`, not date). The pair builder pairs strictly later dates, so same-day duplicates are not used as follow-ups, but the cohort-flow table should state that visits, not dates, were deduplicated.
- **OASIS-2 surviving cohort is 149 of 150 subjects.** One subject is lost to the 2 missing MMSE rows, so the base-paper cohort (150) and AlzTrack's OASIS cohort (149) differ by one subject. Small, but state it.
- **Survival subgroup performance is not uniform.** Notebook 15: CDR 0 test C 0.682 (n=153, 50 events), CDR 0.5 C 0.806 (n=249, 90 events), CDR ≥1 too few events (14) to report. The pooled 0.781 hides a much weaker normal-baseline subgroup.
- **The survival metric code drops horizons silently.** Notebook 15 prints `metric warning: time must be smaller than largest observed time point` in fold 2; `evaluate()` catches the exception and leaves AUC/Brier as NaN for that horizon. Report which horizons were estimable per fold instead of averaging over silent NaNs.
- **The ablation ladder is the paper's strongest honest table.** LogReg 0.616 → 0.620 (ns) → 0.658 (significant) → 0.807 (significant); GBM 0.592 → 0.590 (ns) → 0.611 (ns) → 0.785. The MRI-at-baseline contribution is real for LogReg, **not significant for GBM** — do not claim it unconditionally.

---

# Step 2 — Suspected problems: confirmed or rejected

## Summary

| # | Suspicion | Verdict | Severity | Main evidence |
|---|---|---|---|---|
| 1 | ADNI2 screening CDR is on `v01` but MRI volumes are later, so cleaning drops the scans | **CONFIRMED** (exact VISCODE differs: `v01` vs `init`/`v05`, not `v02`) | **High** | Aggregate counts + `make_pairs` + `filter_complete_cases` |
| 2 | `overlay.py` swaps left/right labels on coronal and axial views | **CONFIRMED** | **High** (clinical credibility) | `overlay.py:184,194,204,214` + RAS synthetic check |
| 3 | `agreement.py main()` uses `per_structure` without defining it | **CONFIRMED** | **High** (agreement result impossible) | `agreement.py:212`; no assignment anywhere |
| 4 | `extraction.py` returns a one-sided volume as the total | **CONFIRMED as an edge case** | Medium | `extraction.py:167` + synthetic one-label test |
| 5 | `validation.py` rejects out-of-range age, but docs say flag and allow | **CONFIRMED** | Medium | `validation.py:129` vs `01` §4 / `03` Phase 7 |
| 6 | Survival results came from a reduced search (`fast=True`) | **PARTIALLY CONFIRMED** | Low–Medium | Notebook 15 cell 2; chosen CoxPH grid unchanged |
| 7 | Numbers disagree between docs and notebooks/reports (stage metrics, test size) | **CONFIRMED** | Medium | Docs vs `cross_sectional_test_metrics.csv`, `adni_test.csv`, test counts |
| 8 | Proposal describes the base paper's task wrongly | **CONFIRMED** | **High** (framing) | Proposal pp. 1–2 vs base paper pp. 1, 7, 11, 13, 17, 21–22 |

### 2.0 Fix status (follow-up pass)

| # | Fix | Where it now lives | Verified by |
|---|---|---|---|
| 1 | Baseline = first visit with a complete baseline | `labeling.build_pairs` + notebook 04 | `test_labeling.py`; read-only rebuild: 6,765 pairs / 2,004 subjects (was 4,448 / 1,239) |
| 2 | Radiological L/R on coronal/axial | `overlay.VIEW_FLIP_H` / `_orient_slice` | `test_overlay.py` (pure orientation test); PNG not visually re-inspected |
| 3 | `agreement.py` NameError | `agreement.main()` | end-to-end test calls `main()` and checks CSV + PNG |
| 4 | One-sided hemisphere must not be the total | `extraction.volumes_from_seg` / `scan_summary` + backend error | `test_extraction_schema.py` |
| 5 | Age: flag and allow, not reject | `validation.validate_visit_inputs` | ML + backend tests; API flag `value_unusual` |
| 6 | Stale numbers in docs | `README`, `01`, `02`, `03`, `ml/README` | 87 ML + 70 backend tests actually run |
| 7 | Base-paper framing | this audit + §3a/§3b; the **proposal PDF itself is unchanged** | READ |

---

## 2.1 ADNI2: CDR at `v01`, volumes at later visits, pairs dropped — CONFIRMED

**What the data shows (VERIFIED, aggregate queries):**

- `adni_clean.csv` has **4,315 ADNI2 rows / 1,029 subjects**.
- ADNI2 `v01`: **1,029 rows, 1,029 subjects, CDR present 1,029, MMSE present 1,028, Hippocampus present 0, ICV present 0.**
- ADNI2 volumes appear on later visits: `v05` 589/715 rows with hippocampus, `v11` 587/615, `v21` 491/542, `init` 222/269.
- `adni_pairs.csv`: **3,425 ADNI2 pairs / 743 subjects**, all with `baseline_VISCODE = v01`, and **0 pairs with a non-null baseline hippocampus or ICV**.
- `adni_features.csv` final: **4,435 rows / 1,239 subjects**, protocol composition:
  - ADNI1: **3,548 rows**
  - ADNI3: **868 rows**
  - ADNI4: **19 rows**
  - **ADNI2: 0 rows**

**Mechanism (READ):**

- `ml/notebooks/04_labeling_adni.ipynb` cell 5: `make_pairs` sorts by `EXAMDATE_x`, then takes `base = g.iloc[0]`. For ADNI2, `v01` is first and has CDR/MMSE but no volumes.
- `ml/src/features.py:267` (`filter_complete_cases`): keeps rows only where **baseline and follow-up volumes are all non-null**. Every ADNI2 pair fails at the baseline step.
- The result is not a random loss: it removes **all 743 ADNI2 subjects** from the pair/fusion model at once.

**Scope nuance.** This does **not** mean ADNI2 is absent from every model:

- The **cross-sectional stage model** includes ADNI2 later visits: `adni_cross_sectional_features.csv` has **2,546 ADNI2 rows**; its test set has **550 ADNI2 rows**.
- The **survival model** also includes ADNI2: `survival_table.csv` has **665 ADNI2 subjects** (147 in test).
- The **pair/fusion model** and the **progression reference** (`adni_train_val.csv`) exclude ADNI2 entirely.

**Why it matters.** The docs call the pair-model cohort "ADNI", but it is ADNI1 + ADNI3 + ADNI4 only. Any paper sentence that says "trained on ADNI2/3" or compares the pair model with the stage/survival models is comparing different cohorts. This is the single largest selection-bias issue in the project.

**Fix (applied, code only).** `ml/src/labeling.py::build_pairs` now takes the baseline as the first visit satisfying `ADNI_BASELINE_REQUIRED` (three volumes + ICV + MMSE + age + sex + education), pairs it with every **strictly later** dated visit, and reports undated rows and subjects with no complete baseline. Notebook 04 calls it instead of the inline `base = g.iloc[0]`; notebook 05 no longer pins the old 4,435-pair reference. `ml/tests/test_labeling.py` covers the skip-the-screening-visit case and the forward-time invariant.

**Verified read-only on the real table (VERIFIED):** 8,945 pairs from 2,150 subjects, of which **6,765 pairs / 2,004 subjects** survive the complete-case filter (old rule: 4,448 / 1,239), 18.3% positive. Protocol composition of the new feature table: ADNI1 3,584; **ADNI2 1,839 (635 subjects)**; ADNI3 876; **ADNIGO 447 (116 subjects)**; ADNI4 19.

**Not done:** the saved artifacts still come from the old pairing — `adni_pairs.csv`, `adni_features.csv`, `adni_train_val.csv`/`adni_test.csv`, `fusion_adni_v2`, `progression_reference_v1.json`, and the survival split that reuses those files. Re-run notebooks 04 → 05 → 07 → 09, then survival, then regenerate the report. **Every pair/fusion number in this audit and in the PDF is pre-fix until that rebuild.**

---

## 2.2 Left/right labels are swapped on coronal and axial overlay panels — CONFIRMED

**Code (READ):**

- `ml/src/overlay.py:184` and `:194` — coronal panels use `h_labels=("R", "L")`.
- `ml/src/overlay.py:204` and `:214` — axial panels use `h_labels=("R", "L")`.
- Sagittal panels (`:224`, `:234`) use `h_labels=("P", "A")`, which is correct for the y axis.

**Orientation check (VERIFIED, synthetic NIfTI):**

- `nib.as_closest_canonical` gives axis codes **`('R', 'A', 'S')`**.
- For coronal `t1_data[:, y, :].T`, column 0 is `x = 0`; in RAS+ that is the **left** hemisphere. The synthetic left-half block had column 0 mean `1.0`, column 9 mean `0.0`.
- For axial `t1_data[:, :, z].T`, column 0 is again `x = 0`, i.e. left.
- The code places `h_labels[0] = "R"` at the left edge. So the image is labelled **R on the patient's left** and **L on the patient's right** on exactly the two views where it matters.

**Interpretation.** The arrays are not flipped; only the text labels are wrong. If the intended convention is radiological (image left = patient right), the image must be flipped (`np.fliplr` or equivalent) and the labels left as `R/L`. If the intended convention is neurological (image left = patient left), the labels must be `L/R`. Right now the code does neither.

**Why it matters.** A clinician reviewing the hippocampus/ventricle overlay will see the hemisphere labels reversed. This is a credibility and safety issue, even if the volumes themselves are correct.

**Fix (applied).** Coronal and axial panels are now mirrored (`VIEW_FLIP_H`) so image-left is patient-right — the radiological convention the `R`/`L` labels were written for — while sagittal panels are not mirrored because their horizontal axis is A/P. `_orient_slice` and the per-view table are unit-tested. The rendered PNG was **not** visually re-inspected in this pass; that is the one check still owed (open one patient overlay in the app).

---

## 2.3 `agreement.py main()` raises `NameError` — CONFIRMED

**Code (READ):**

- `ml/src/agreement.py:212`: `write_csv(per_structure, args.out, subject_rows)`.
- `per_structure` appears only as the **parameter name** of `write_csv` at `:147` and inside its body at `:154`.
- `main()` defines `subjects, pairs, subject_rows = collect_with_subjects(...)`; it never defines `per_structure`.
- The obvious missing line is something like `per_structure = {name: bland_altman(values) for name, values in pairs.items()}`.

**Why the tests did not catch it (READ):** `ml/tests/test_agreement.py` tests `volume_mm3`, `bland_altman`, `compare_subject`, `find_seg`, and `collect_with_subjects`; it never calls `main()`.

**Why it matters.** The planned FastSurfer-vs-FreeSurfer agreement result was not only blocked by the FreeSurfer licence — the command itself could not run. This was a code bug, not a data-access limitation, and it would have been wrong to write "the agreement check is outstanding because of the licence."

**Fix (applied).** `main()` now builds `per_structure = {name: bland_altman(values) ...}` before `write_csv`. A new test calls `main()` end to end on three synthetic paired subjects and asserts the CSV and Bland–Altman PNG are produced — the exact path that was broken. It runs without FreeSurfer; only the real paired data is still missing (§2.9).

---

## 2.4 One-sided volume returned as the total — CONFIRMED as an edge case

**Code (READ):**

- `ml/src/extraction.py:167`:
  `out[name] = float(sum((data == i).sum() for i in have) * vox) if have else None`
- `have` is the subset of `ids` present in the segmentation. For hippocampus `ids = (17, 53)`.
- If only label 17 is present, `have = [17]`, and the function returns the **left-side volume alone** as `Hippocampus`. It records `_missing` (`labels absent: [53]`), but the numeric value is still returned.

**Synthetic check (VERIFIED):**

- A 6×6×6 segmentation with only label 17 in an 8-voxel block returned:
  `{'Hippocampus': 8.0, ..., '_missing': ['Hippocampus (labels absent: [53])', ...]}`

**Downstream risk (READ):** `backend/app/services/extraction.py` checks only `if v is None` and raises when a structure is missing. It does **not** reject a one-sided value. A segmentation with one hippocampal label present would therefore be scored as if the total hippocampus were half its true size.

**Real-world likelihood.** Normal FastSurfer output contains both labels, so this is an edge case, not the usual path. But it is exactly the kind of silent failure that should be guarded.

**Fix (applied).** `volumes_from_seg` now returns `None` unless **both** labels of a structure are present, and records the absent ids in `_missing`. `scan_summary` carries `_missing` through, and `backend/app/services/extraction.py` includes it in the failure message instead of a bare "missing structures". The new `ml/tests/test_extraction_schema.py` locks the three DKT label pairs, the mm³ unit, the exact keys the backend maps, and the one-sided case (a label-17-only segmentation is `None`, not 8 mm³).

---

## 2.5 Age is rejected, but the design says flag and allow — CONFIRMED

**Code (READ):**

- `ml/src/validation.py:129`:
  `res.errors.append(f"age {x['age']:g} is outside the range the models were built on ({age_min:g}-{age_max:g})")`
- Because it is appended to `errors`, `ValidationResult.ok` is `False` and the visit is rejected.

**Synthetic check (VERIFIED):** `validate_visit_inputs({..., 'age': 40, ...})` returns
`['age 40 is outside the range the models were built on (50-104)']`.

**Documentation (READ):**

- `01_PROJECT_STRUCTURE.md` §4 says "age-range flagging".
- `03_EXECUTION_PLAN.md` Phase 7 says "age-range flagging".
- `02_DATA_PIPELINE_AND_MODEL_TRAINING.md` §12 (per the plan) describes input validation with age-range flagging.

**Interpretation.** The implementation is stricter than the design. Either the design should say "reject outside 50–104" (defensible: the model was not trained there), or the code should add a warning and allow the score with a visible out-of-range flag. Pick one and make code, docs, and UI agree. Right now a 49-year-old patient cannot be scored at all, which contradicts the "flag and allow" wording.

**Fix (applied): flag and allow.** Age is now an **error only outside the plausible adult range 18–110** (bad parse, wrong unit). Inside that, an age outside the trained 50–104 produces a **warning**, so the visit is scored and the API returns it as a `value_unusual` flag next to the prediction. `ml/tests/test_validation.py` and `backend/tests/test_scoring.py` assert both halves (40/49/105 score with a warning; 12/200 are errors), and the old backend test that expected a rejection at 30 was updated to the agreed policy.

---

## 2.6 Survival run used `fast=True` — PARTIALLY CONFIRMED

**Evidence (READ/VERIFIED):**

- `ml/notebooks/15_survival_model.ipynb` cell 2: `m.main('../data', '../reports', '../models', fast=True)`.
- `ml/src/train_survival.py:113–121` (`model_zoo`):
  - **CoxPH (ridge)** grid is `alpha = [0.01, 0.1, 1.0, 10.0]` **regardless of `fast`**.
  - **RandomSurvivalForest**: `n_estimators=150 if fast else 300`; `min_samples_leaf=[15,40] if fast else [10,25,50]`; `max_features=["sqrt"] if fast else ["sqrt", None]`.
  - **GradientBoostingSurvival**: `n_estimators=[100] if fast else [100,300]`; `max_depth=[2,3]` in both.
- `survival_test_results.csv` reports the **chosen model as CoxPH (ridge)**, C-index **0.781** (95% CI **0.748–0.817**), time AUC **0.848 / 0.820 / 0.868**.
- `survival_cv_summary.csv` reports all three families; CoxPH CV C-index **0.738 ± 0.028**, GBS **0.740 ± 0.028**, RSF **0.739 ± 0.027**.

**Verdict.** The *chosen CoxPH model* was **not** tuned on a reduced grid. The *comparison against RSF and GBS* used reduced grids for those two families. So "the survival results came from a reduced search" is true for the model-family comparison, false for the final CoxPH hyperparameter search.

**What to write.** If the paper says "we compared CoxPH, RSF and GBS," add: "RSF and GBS were run with a reduced grid for runtime; CoxPH, the selected model, used the full grid." If space permits, rerun the full grids once and report both.

---

## 2.7 Documentation and report numbers disagree — CONFIRMED

| Claim | Where it is written | Saved artifact says | Verdict |
|---|---|---|---|
| Stage accuracy **67.3%** | `02_DATA_PIPELINE_AND_MODEL_TRAINING.md:209`; `ml/README.md:140` | **67.61%** (`cross_sectional_test_metrics.csv`) | Reconciled |
| Stage macro-F1 **0.667** | same two files | **0.6704** (67.04%) | Reconciled |
| Stage macro-AUC-OVR **0.842** | same two files; `03_EXECUTION_PLAN.md:84` | **0.8486** (84.86%) | Reconciled |
| XGBoost CV **0.836 vs 0.823** | `02_DATA_PIPELINE_AND_MODEL_TRAINING.md:209` | **0.833 vs 0.832** (notebook 10) | Reconciled |
| Pair test set **956 pairs / 248 subjects** | `03_EXECUTION_PLAN.md:71` | **888 pairs / 246 subjects** (`adni_test.csv`) | Reconciled |
| OASIS "test 46 pairs / 30 subjects" | `03_EXECUTION_PLAN.md:71`; RQ3 below | **no holdout**: 5-fold CV, 44–45 pairs / 7–8 conversions per fold (`oasis2_cv.csv`) | Fixed in this audit |
| ML tests **43 passing** | `01_PROJECT_STRUCTURE.md:109,263`; `ml/README.md:154`; `README.md` | **87 passed** (81 + 3 stage-CI + 3 survival split/horizon tests) | Reconciled |
| Backend tests **57 passing** | `01_PROJECT_STRUCTURE.md:145,266`; `03_EXECUTION_PLAN.md:130`; `README.md` | **70 passed** (run this pass) | Reconciled |

**Stage confusion matrix (VERIFIED, `cross_sectional_confusion_matrix.csv`):**

| True \ Pred | Normal | MCI | Alzheimer's-consistent |
|---|---:|---:|---:|
| Normal | 460 | 296 | 0 |
| MCI | 167 | 696 | 70 |
| Alzheimer's-consistent | 3 | 96 | 163 |

- Total = **1,951 visits**.
- Accuracy = (460 + 696 + 163) / 1,951 = **67.61%**.
- Majority-class baseline (always MCI) = 933 / 1,951 = **47.82%**. The stage model is **+19.8 pp** over always-MCI, not a marginal gain.
- Per-class recall: Normal **60.85%**, MCI **74.60%**, Alzheimer's-consistent **62.21%** (`cross_sectional_per_class_recall.csv`).

**Why it matters.** The PDF/summary may quote 67.6%, while `ml/README` and the pipeline doc say 67.3%. A reviewer who opens the CSV will see the mismatch. Reconcile every number to the saved CSV, or regenerate the docs from the CSVs.

**Status.** All six document-level rows were reconciled in this pass against the saved CSVs and the suites that were actually run (74 ML, 70 backend). The stage model was **not** retrained, so no metric changed — only the prose and the test counts did. The PDF report still needs one regeneration after the pair-model rebuild (§2.1), because the fusion numbers in it are pre-fix.

---

## 2.8 Proposal misdescribes the base paper's task — CONFIRMED

**Proposal says (READ, pp. 1–2):**

- "The base study for this project is Ghiasi et al. (2026), which establishes a leakage-free, subject-level evaluation benchmark for **MCI-to-Alzheimer's conversion prediction** on the OASIS-2 cohort."
- "Base paper contribution: the group-aware, leakage-free evaluation protocol for **MCI-to-Alzheimer's conversion prediction**, and its benchmarking on the OASIS-2 cohort."

**Base paper actually does (READ):**

- Title: "Explainable machine learning for **predicting longitudinal dementia status**: Establishing a leakage-free benchmark."
- Abstract (p. 1): "Leveraging the longitudinal OASIS-2 cohort … inclusion of CDR in predictor sets … inappropriate splitting … inadequate incorporation of temporal dynamics."
- Methods (p. 7): 150 subjects, 373 MRI sessions; groups are **without dementia (72 subjects / 190 sessions), with dementia (64 / 146), converted (14 / 37)**. The `Group` column is **subject-level**: the 37 sessions are the visits of the 14 subjects who converted, including visits before their diagnosis; the paper does not define a separate per-visit conversion label.
- Methods (p. 11): **80/20 subject-level split**; 5-fold group-aware CV on training only; SMOTE+Tomek applied to the training set only; held-out 20% test set scored once.
- Results (p. 17): "only **12 converted cases** available for evaluation"; the paper explicitly says longitudinal conversion prediction remains limited and that the class-specific differences may not be statistically robust.
- Table 2 (p. 13): **3-class** precision/recall/F1/ROC-AUC/PR-AUC/accuracy for CB, ET, RF, LGBM, SVC.
- Test composition (p. 21): **30 unique subjects (15 female, 15 male), 35 female visits + 41 male visits = 76 visits**; Table 3 reports sex-stratified performance and finds disparities.
- Limitations/future work (p. 22): small OASIS-2 sample and restricted feature range; the authors explicitly name **ADNI/AIBL external validation** as future work.
- Explainability (pp. 18–20): SHAP analysis for SVC and LGBM; MMSE dominates SVC, while education/age/eTIV dominate LGBM.

**Verdict.** The base paper is a **3-class classification of visits using a subject-level, retrospective group label** (without dementia / with dementia / converted), not a binary **MCI→AD conversion** prediction and not a prospective per-visit conversion model. The proposal's phrase "MCI-to-Alzheimer's conversion prediction" is not what Ghiasi et al. evaluate, even though "converted" is one of their three classes. The paper's leakage controls are real (CDR excluded, subject-level split, past/concurrent temporal features), but the converted label itself is assigned from the subject's eventual outcome; early visits of converters are therefore labelled with future information. That is acceptable for retrospective group classification, but it is not the same as predicting conversion at a visit.

**Also:** the proposal says the base study "identifies **two** leakage risks"; the base paper's abstract names **three** gaps (CDR inclusion, splitting, temporal dynamics). That is a smaller but real misdescription.

**Why it matters.** The entire novelty framing ("we extend the base paper's conversion protocol to ADNI") is built on a task the base paper did not run. A reviewer who knows the base paper will catch this immediately. Rewrite the framing as: "the base paper establishes a leakage-free **3-class dementia-status benchmark on OASIS-2**; we adopt its subject-level evaluation discipline and apply it to a different task (stage / interval / survival) on ADNI."

**Novelty consequence.** Ghiasi et al. already report SHAP (pp. 18–20) and sex-stratified performance (p. 21, Table 3), and they explicitly name ADNI/AIBL external validation as future work (p. 22). So "explainable", "fairness-aware" and "apply the protocol to ADNI" are not differentiators by themselves. The differentiator has to be the **different task + deployed system + prospective/survival evaluation**, not the base paper's protocol.

---

## 2.9 FastSurfer vs FreeSurfer: what exists now, and the Monday lab-PC step

**What exists (VERIFIED/READ).**

- OASIS-2 tabular volumes (`eTIV`, `nWBV`, `ASF`) for all 371 cleaned sessions — these are OASIS's own FreeSurfer-derived measures, not a re-run.
- FastSurfer 2.7.0 `--seg_only` on **13 OASIS-2 first-visit scans** in Colab, 13/13 successful, median 400.7 s (`extraction_results.csv`), with the three ROIs extracted from `aparc.DKTatlas+aseg.deep[.withCC].mgz`.
- MaskVol → ICV proxy fitted against OASIS eTIV: **r = 0.984**, leave-one-out mean absolute error **3.12%**, worst **9.42%** (`icv_proxy_v1.json`, `ml/README.md`). This is a **proxy calibration**, not tool agreement: it says the head-size proxy tracks eTIV, not that FastSurfer volumes match FreeSurfer volumes.
- `agreement.py` now runs (fix in §2.3) and expects exactly the folder layout the Colab batch writes: `<fastsurfer_root>/<MRI ID>/mri/...` against `<recon_root>/<sid>/mri/aparc+aseg.mgz`.

**What is missing.** `recon-all` outputs for the same T1s. This PC cannot run FreeSurfer/VM-heavy work (VRAM), so the plan is the lab PC on Monday.

**Monday plan (one command per stage).**

1. Copy/reuse the existing Colab FastSurfer subject folders as the `--fastsurfer` root. Do **not** re-segment.
2. Run `recon-all -all` on the same 10–15 T1s (extend to 30 if time allows) into a FreeSurfer `SUBJECTS_DIR`.
3. `python agreement.py --fastsurfer <colab_root> --recon <SUBJECTS_DIR> --out ../reports/agreement.csv` → per-structure bias, 95% LoA, MAPE, r, plus `_subjects.csv` and a Bland–Altman PNG.
4. Only then score the shipped stage and survival models twice (FreeSurfer volumes vs FastSurfer volumes) and report paired Δaccuracy / Δmacro-F1 / ΔC-index with subject-level CIs.

**Expected caveat to write down.** FastSurfer's entorhinal value is a DKT **voxel count**, while FreeSurfer's is a surface-based volume; expect a systematic offset there even if hippocampus and ventricles agree closely. Do not present the three structures as equally comparable.

**Minimum defensible claim if `recon-all` fails:** the extraction is proxy-calibrated (r 0.984, LOO 3.12%) and agreement was **not** measured. Do not describe the 13 scans as an agreement study.

---

## 2.10 Class imbalance: what was actually done, per model

The short answer is **yes, three different mechanisms in three different places, and the choice was measured rather than assumed** — but the write-up must not say "we used SMOTE", because the measured result was that SMOTE+Tomek did **not** help.

| Model | Mechanism | Where | Result |
|---|---|---|---|
| OASIS-2 baseline (binary pair) | **SMOTE+Tomek vs `class_weight="balanced"`**, compared head-to-head; resampling inside an `imblearn` Pipeline so it is fitted on the training portion of every inner and outer fold only | notebook 08, cells 1–8 | 9 paired comparisons: mean **+0.8 AUC points** for SMOTE+Tomek, **1 better, 1 worse, 7 indistinguishable**. SVC accuracy 61.1% (SMOTE) vs 77.4% (weighting) on the 7-feature set — resampling hurt the model that matters. **Not adopted.** |
| Fusion / interval (binary) | `class_weight="balanced"` (LightGBM) and `scale_pos_weight = neg/pos` (XGBoost); **no SMOTE**; isotonic calibration; three operating points | notebook 09 | Prevalence 20.7%; shipped threshold 0.2664 → sensitivity 59.8%, specificity 85.7%, precision 52.1%. |
| Stage (3-class) | `None` vs `balanced` vs **custom weights** `{0:1, 1:1.5, 2:1.5}` and `{0:1, 1:2, 2:1.5}` | notebook 10, cell 12 | `balanced` is frequency-inverse and MCI is the **majority** (47.8%), so it assigned MCI the **lowest** weight and MCI recall fell to **57.0%**; custom 1.5× gives **65.7%** at +6.4 pp Normal-recall cost. Shipped `custom_mci_1.5x`. MCI threshold override swept and **shipped disabled** (no threshold within the 10 pp Normal-recall cost cap). |
| Survival | **None** (no resampling, no event weighting) | `train_survival.py` | Not applicable in the usual sense: censoring is handled by the partial likelihood / risk sets. Event rate 779/2,150 (36.2%) dev, 154/446 (34.5%) test. |
| Ablation ladder / leakage demo / frozen OASIS artifact | `class_weight="balanced"` for consistency, not tuned | `ablation_ladder.py`, `leakage_demo.py`, `freeze_models.py` | Fine for a diagnostic; do not cite these as imbalance experiments. |

**The methodological point worth a sentence in the paper:** resampling is inside the pipeline (`SMOTETomek` before the classifier, after the fold split), so no synthetic sample ever crosses from train into validation or test. The test set is never resampled. Doing SMOTE before splitting is the classic version of the leakage this project is built to avoid.

**Gaps before submission.**

- **Resolved this pass — declared and installed.** `imbalanced-learn>=0.12` is now in `ml/requirements.txt` and installed in `ml/.venv311` (0.14.2), so notebook 08's SMOTE arm reproduces instead of silently falling back.
- **Resolved this pass — the 3-class test exists** (`ml/src/stage_imbalance.py`, results in §2.11). Headline: SMOTE+Tomek alone gains **+1.1 macro-F1 points** (95% CI +0.1 … +2.2, p = 0.036), but that is a boundary shift toward AD (AD recall 55.6 → 65.0, MCI recall 69.2 → **56.7**, AD precision 71.9 → 64.0, macro AUC **unchanged** 0.812 → 0.815). With the custom weights retained it is null (+0.3, CI −0.7 … +1.3, p = 0.63). **The shipped weighting stands.**
- **`train_fusion.py` and `train_baseline.py` are 0-byte stubs** (documented as such in `01_PROJECT_STRUCTURE.md` and `ml/README.md`, but `02_DATA_PIPELINE…` §8.1 still names `train_baseline.py` as the trainer, and `features.py`'s docstring still says those modules import it). All imbalance handling therefore lives in notebook code, not in a runnable script.
- **Accuracy is the wrong headline at these prevalences.** Fusion all-negative accuracy is 79.3%; OASIS all-negative is 83.3%; stage always-MCI is 47.8%. Report sensitivity/specificity/precision with the operating point, and keep accuracy only alongside them.

---

## 2.11 E8 and the stage-imbalance test — results (run 2026-12-04)

Both were run from `ml/src` with `ml/.venv311` on this PC. Outputs: `ml/reports/e8_stacked_cv.csv`, `e8_stacked_summary.json`, `e8_stacked_coefficients.csv`, `stage_imbalance.csv`, `stage_imbalance_summary.json`.

### E8 — stage-conditioned survival: clean null

1,704 dev subjects / 625 events. Nested 5-fold outer CV; stage probabilities out-of-fold in every outer-train fold; the frozen test set was **not** read.

| Model | C-index (mean of 5 folds) | Pooled out-of-fold C | Time AUC 1 / 2 / 3 y |
|---|---|---|---|
| Cox, 7 baseline features | 0.738 | 0.737 | 0.742 / 0.795 / 0.807 |
| Cox + P(MCI) + P(AD) | 0.738 | 0.737 | 0.743 / 0.796 / 0.807 |

**ΔC = −0.000, 95% CI −0.003 … +0.002, p = 0.93** (subject-level paired bootstrap, 1,000 resamples). Coefficients on all dev are small: P(MCI) HR 1.175 per SD (1.06 per +0.1 probability), P(AD) HR 1.119 per SD (1.06 per +0.1).

**Why it is null, stated plainly:** the stage head is fitted on **the same seven baseline features** the Cox model already uses, so P(stage) is close to a deterministic recoding of the Cox covariates. The ridge penalty absorbs it and nothing is added. The finding is therefore *redundancy given the shared input set*, not *complementarity*.

**What a non-null version would require** (future work, not this project): stage information on inputs the Cox model does not have (APOE4, FAQ/ADAS13, cortical thickness), or a joint/multi-state formulation that shares a representation instead of stacking predictions. Do not describe the current result as a two-head gain.

### Stage imbalance — AD is 13.4% of 7,805 train/val visits

Subject-grouped 5-fold, fixed LightGBM, resampling inside the pipeline (fold-train only):

| Arm | Accuracy | Macro-F1 | Macro AUC | Normal recall | MCI recall | AD recall | AD precision | Predicted AD rate |
|---|---|---|---|---|---|---|---|---|
| none | 65.3 | 64.7 | 81.4 | 71.3 | 63.0 | 56.0 | 71.1 | 10.6 |
| **custom 1 / 1.5 / 1.5 (shipped)** | 64.8 | 64.2 | 81.2 | 62.4 | **69.2** | 55.6 | 71.9 | 10.4 |
| SMOTE+Tomek | 65.5 | **65.4** | 81.5 | 76.6 | 56.7 | 65.0 | 64.0 | 13.6 |
| SMOTE+Tomek + custom weights | 64.4 | 64.5 | 81.2 | 69.4 | 60.2 | **65.1** | 63.2 | 13.8 |

- SMOTE+Tomek alone vs the shipped weights: **+1.1 macro-F1 points** (95% CI +0.1 … +2.2, p = 0.036).
- SMOTE+Tomek **with** the custom weights vs the shipped weights: **+0.3** (95% CI −0.7 … +1.3, p = 0.63).
- **The gain is a boundary shift, not better ranking.** Macro AUC moves 0.812 → 0.815 (noise). AD recall rises 9.4 pp but MCI recall falls **12.5 pp** and AD precision falls 7.9 pp. Under this project's stated cost policy (missing MCI is the costliest error) that is a bad trade, so the shipped weighting stands.
- For completeness, the shipped weights themselves trade **+6.2 pp MCI recall** for **−8.9 pp Normal recall** against the unweighted arm — a deliberate, documented policy, not an accident.

**Caveat on both SMOTE arms — it interpolates between visits of the same subject.** The unit of analysis here is the visit, and the grouped folds only guarantee that a subject is not split *across* folds. Inside a single training fold a subject with several visits contributes several minority-class rows, and SMOTE (`k_neighbors=3`) can pick two visits of the *same* subject as the pair it interpolates between. Those synthetic rows are within-subject interpolations, not new patients: the resampled fold is less diverse than its row count suggests and its effective number of subjects is unchanged. Tomek can additionally delete real visits. So both SMOTE arms carry an optimistic bias of unknown size that the subject-level bootstrap CI does **not** cover — a further reason not to ship them, and the reason the weights-retained comparison (+0.3, p = 0.63) is the trustworthy null. A subject-aware variant (e.g. a sampler applied only across subjects, or one row per subject per fold) would be needed before reading any SMOTE gain as a real one, and is not claimed here.

**One-line paper statement:** resampling did not improve the stage model's discrimination; on the rare class it only moved the decision boundary, at a cost to MCI recall that the deployment policy rejects.

---

## Further issues found (beyond the eight)

### F1. Cohort inconsistency across the three models — High

The three shipped models are not trained/evaluated on the same ADNI cohort:

| Model | Cohort in the saved table | ADNI2 included? |
|---|---|---|
| Stage (`cross_sectional_adni_v3`) | 2,991 subjects / 9,756 visits; test 598 subjects / 1,951 visits | **Yes** (2,546 rows; 550 test) |
| Survival (`survival_adni_v1`) | 2,150 subjects / 779 events; test 446 subjects / 154 events | **Yes** (665 subjects; 147 test) |
| Fusion/interval (`fusion_adni_v2`) | 4,435 pairs / 1,239 subjects; test 888 pairs / 246 subjects | **No** (0 ADNI2) |

Any paper table that places stage, survival and fusion metrics side by side must state this. A reviewer will otherwise assume one cohort.

### F2. No confidence intervals for the stage model — Medium

`cross_sectional_test_metrics.csv` contains point estimates only. The survival model has a bootstrap C-index CI; the stage model does not. Add subject-level bootstrap CIs for accuracy, macro-F1 and macro-AUC-OVR (1,000–2,000 resamples, same test set, test scored once). This is cheap and directly answers "how stable is 67.6%?"

**Fix (applied).** `ml/src/stage_metrics_ci.py` re-scores the frozen test table with the frozen artifact (no refit, no threshold change, no model selection) and writes `reports/cross_sectional_test_metrics_ci.csv`: 95% percentile CIs from 1,000 subject-level resamples, keeping all of a subject's visits together and dropping any draw that loses a stage (macro-AUC-OVR is undefined without all three). Recomputed point estimates must match the saved table or the script exits non-zero. **Measured:** accuracy 0.6761 (0.6458–0.7054), macro-F1 0.6704 (0.6373–0.6992), macro-precision 0.6898 (0.6553–0.7205), macro-recall 0.6589 (0.6242–0.6912), macro-AUC-OVR 0.8486 (0.8280–0.8678) on 1,951 visits / 598 subjects. Quote the ±3 pp width next to the 67.6% — that is the answer to "how stable is it?".

### F3. The shipped fusion threshold is not clinically conservative — Medium/High

`fusion_adni_operating_point.csv` and `fusion_adni_test_metrics.csv`:

| Threshold | Accuracy | Precision | Sensitivity | Specificity | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| 0.5 (default) | 84.46 | 70.54 | **42.93** | 95.31 | 53.38 | 82.46 |
| 0.2664 (`f1_tuned`, shipped) | 80.29 | 52.13 | **59.78** | 85.65 | 55.70 | 82.46 |
| sensitivity-targeted 85% | 60.02 | 32.66 | **87.50** | 52.84 | 47.56 | 82.46 |

At the shipped threshold, **40.2% of true progressors are missed**. That may be acceptable for a triage/decision-support tool, but the paper must say it explicitly and justify the choice (F1 vs clinical cost). Report all three operating points, not just the best-looking one.

### F4. The stage model's MRI contribution is not isolated — Medium

The base paper found MMSE dominated SVC (Ghiasi et al., pp. 18–19). Separately, Ansart et al.'s quantitative review found that T1 MRI used alone reported significantly lower AUC, and that adding other modalities to cognition did not significantly improve AUC in the MCI→AD literature (pp. 11–12, Table 1). AlzTrack's stage model uses MMSE + demographics + three normalized volumes. There is no stage-model ablation showing whether the MRI volumes add beyond MMSE. The existing ablation ladder is for the **pair/fusion** task (`ablation_ladder.csv`: LogReg 0.616 → 0.620 → 0.658 → 0.807; GBM 0.592 → 0.590 → 0.611 → 0.785), where the big jump comes from follow-up deltas/rates — not a baseline-only stage model. Add a stage ablation: MMSE-only → +demographics → +volumes, same split, macro-F1/AUC with CIs. Without it, the reviewer's "is the MRI needed?" question has no answer.

### F5. No survival ablation against clinical/trivial baselines — Medium

The survival model's C-index 0.781 is compared with the KM null only inside `evaluate` (Brier skill), not reported as a separate baseline. Add:

- KM / always-stable (C-index 0.5 by definition; time AUC 0.5);
- MMSE-only Cox;
- demographics-only Cox;
- volumes-only Cox;
- combined Cox (current).

Same split, same horizons, bootstrap CIs. This is the cleanest way to show the model is not just a cognitive-score model.

### F6. `assign_split` for unseen survival subjects is random, not stratified — Low/Medium

`ml/src/train_survival.py:106`: `split[i] = "test" if rng.random() < test_frac else "dev"` for subjects not in the old pair split. Because the old pair split contains **no ADNI2** subjects, all 665 ADNI2 subjects are assigned by this random rule. The resulting test event rate is 154/446 = **34.5%** vs 779/2150 = **36.2%** overall — close, but not guaranteed. Use a stratified group split over event status for reproducibility.

**Fix (applied).** Unseen subjects are now assigned by a seeded draw **stratified on event status**, so each stratum keeps `test_frac` in test and the split reproduces exactly; subjects already in the old pair split keep their role unchanged, so the existing dev/test partition does not move. `ml/tests/test_train_survival.py` covers the role preservation, the per-stratum draw and reproducibility. The saved survival numbers were **not** regenerated, so `survival_test_results.csv` still reflects the old draw; re-running `train_survival.py` will change the test event rate by design.

### F7. `brief_number_audit.tsv` is malformed — Low

The file contains only two rows (`51.9`, `85.5`) with long narrative fragments in the `context` column. It is not a usable number audit. Regenerate it as a proper table (metric, value, source file, line, status) or remove it. Do not cite it in the paper.

**Fix (applied).** The script now splits the brief on its headings, files every unmatched number under the section it belongs to, reports matched/unmatched counts, and writes `value, unit, section, context`. **Regenerated:** 683 numeric tokens, **681 matched** to a saved table, **2 unmatched** — both from one deliberate sentence in §10 that quotes the superseded fusion table ("the earlier table recorded 81.9% AUC and 51.9/59.8/85.5"). That is a historical correction note, not a claim; the audit is clean, and those two numbers must never be cited as results.

### F8. Agreement and extraction-schema gaps — Medium

- `agreement.py` is fixed and its `main()` is tested, but no `recon-all` output exists. Run 10–15 paired subjects on the lab PC and report Bland–Altman per structure (§2.9). Until then, "FastSurfer agreement" is an open gap, not a result.
- `test_extraction_schema.py` is **written** (it was missing when this audit was first drafted): it fixes the DKT label pairs, the mm³ unit, the keys the backend maps and the one-sided-hemisphere case, so a change to `extraction.py`'s contract now fails a test instead of only a runtime check.

### F9. Stage v4 selection needs a pre-specified rule — Medium

`stage_v4_experiment.csv`:

| Arm | Scope | n | Accuracy | Macro-F1 | Macro-AUC |
|---|---|---:|---:|---:|---:|
| shipped v3 | full test | 1,951 | 67.61 | 67.04 | 84.86 |
| C ordinal + regions | full test | 1,951 | **69.40** | 68.35 | 85.10 |
| C ordinal + regions | regions measured | 346 | **63.01** | 62.05 | 80.44 |

The v4 arm looks better on the full test set but worse on the 346-visit region-measured subset. Choosing v3 is defensible, but the paper must state the rule **before** seeing both numbers (e.g. "a candidate must not lose more than X points on the region-measured subset"). Otherwise it reads as cherry-picking.

### F10. No external validation of the shipped ADNI models — High for claims

The OASIS-2 baseline (`baseline_oasis2_pooled_oof_metrics.csv`) is a **binary pair model** with pooled OOF ROC-AUC **70.21%** (accuracy 77.38, precision 33.33, sensitivity 35.14, specificity 85.87). It is **not** the shipped stage/survival model applied to OASIS-2. The app's claim "works on a new scan" is supported by extraction + scoring, but not by an external validation study. State this plainly.

---

# Deliverable 1 — Two-day reading plan

**Dates:** Saturday 5 December 2026 and Sunday 6 December 2026. **Target:** ~8 hours/day, blocks ≤90 minutes, 15-minute breaks between blocks. **Order:** base paper → proposal → leakage/review papers → ML code in pipeline order.

## Day 1 — The literature and the framing (Saturday 5 Dec)

| Block | Time | Exact material | 3 questions you must answer from memory | One small task | If behind |
|---|---|---|---|---|---|
| 1 | 08:30–09:45 (75 min) | Ghiasi et al. 2026, **pp. 1–7**: abstract, introduction, OASIS-2 description, group definitions | (1) What are the three gaps the paper names? (2) How many subjects/sessions, and how are the three groups defined? (3) Which feature is excluded to prevent target leakage? | Write a 5-line summary of the base paper's **task** (3-class status, not binary conversion). | Do not skip; this is the anchor. |
| 2 | 09:45–11:00 (75 min) | Ghiasi et al. 2026, **pp. 7–11**: encoding, feature engineering, split protocol | (1) What exactly is grouped in the split? (2) What is the train/test ratio? (3) Which features are engineered from previous visits? | Copy the split protocol into your notes in your own words (subject-level, 80/20, 5-fold group CV on train only). | Skip the encoding details; keep the split. |
| 3 | 11:15–12:30 (75 min) | Ghiasi et al. 2026, **pp. 12–17**: Table 2, model comparison, class-specific results | (1) SVC vs LGBM: which metric does each win? (2) How many converted cases are in the test set? (3) What does the paper say about statistical robustness? | Recreate Table 2's SVC and LGBM rows in a spreadsheet, with the test-set size and the 12-converted caveat. | Read only Table 2 + p. 17; skip the radar chart discussion. |
| 4 | 13:30–14:45 (75 min) | Proposal **pp. 1–4** (§1–§4): base-paper framing, gap, objectives | (1) What does the proposal claim the base paper predicts? (2) What are the four objectives? (3) What is explicitly adopted vs claimed as original? | Highlight every sentence that describes the base paper; mark each as accurate/inaccurate. | Keep pp. 1–2; skip the objectives detail if needed. |
| 5 | 14:45–16:00 (75 min) | Proposal **pp. 4–8** (§5–§8): data flow, evaluation plan, risks | (1) What are the primary and secondary datasets used for? (2) Which metrics are promised? (3) What are the stated risks and mitigations? | List every promised metric/experiment that is **not** in the saved reports. | Skim; focus on the evaluation and risk sections. |
| 6 | 16:15–17:30 (90 min) | Yagis et al. 2021, **pp. 1–3**: abstract, leakage definition, datasets, headline result | (1) What kind of leakage is studied? (2) What is the inflation on OASIS and ADNI? (3) Why is slice-level splitting wrong for 3D MRI? | Write one paragraph applying Yagis to **visit-level** splitting in ADNI. | Read abstract + headline numbers only. |
| 7 | 17:30–18:30 (60 min) | Ansart et al. 2021, **pp. 1–2 + results tables**: 172 articles/234 experiments, methodological issues, stable baseline | (1) How many articles/experiments? (2) Which methodological issues are common? (3) What does the review say about short-term prediction vs "stays stable"? | Write the three evaluation rules your paper will follow because of Ansart. | Read abstract + the test-set/stable-baseline paragraphs only. |

**Full-text update (after the audit read all 25 pages of Ghiasi):** the base paper already reports SHAP (pp. 18–20) and sex-stratified performance (p. 21, Table 3), and names ADNI/AIBL validation as future work (p. 22). Read those pages before writing the novelty section; they are why "explainable" and "apply to ADNI" are not differentiators.

## Day 2 — The code in pipeline order (Sunday 6 Dec)

| Block | Time | Exact material | 3 questions you must answer from memory | One small task | If behind |
|---|---|---|---|---|---|
| 1 | 08:30–09:45 (75 min) | `ml/src/splitting.py` + `ml/tests/test_splitting.py` | (1) How does `StratifiedGroupKFold` keep subjects together? (2) What does `assert_no_subject_leakage` check? (3) Why is a plain `GroupShuffleSplit` not enough on small data? | Trace one split by hand: which index sets go to train/test, and what would leak if you shuffled rows. | Read only `get_holdout_split` and the leak test. |
| 2 | 09:45–11:00 (75 min) | `ml/src/labeling.py`, `ml/src/features.py`, `ml/notebooks/04_labeling_adni.ipynb` **cell 5 + cell 11** | (1) How is a pair built and how is the label defined? (2) Which columns are dropped as leakage? (3) Why does `v01` become the baseline even when it has no volumes? | Reproduce the aggregate ADNI2 count: `v01` rows = 1,029, baseline volumes = 0. | Read `make_pairs` and `filter_complete_cases`; skip the rest. |
| 3 | 11:15–12:30 (75 min) | `ml/src/train_survival.py` + `ml/reports/survival_test_results.csv` + `survival_cv_summary.csv` | (1) How are event and time defined? (2) Which features are baseline-only? (3) What does `fast=True` change, and which model was chosen? | Recompute the test event rate (154/446 = 34.5%) and compare with overall (779/2150 = 36.2%). | Read `build_survival_table`, `model_zoo`, `main`; skip `cv_compare` internals. |
| 4 | 13:30–14:45 (75 min) | `ml/src/overlay.py` + `ml/src/extraction.py` + `ml/tests/test_overlay.py` | (1) Which labels are hippocampus/ventricles/entorhinal? (2) Which axis is horizontal on coronal/axial? (3) What happens if one hemisphere label is missing? | Draw the coronal slice on paper: mark x=0, x=nx−1, and where the code puts "R"/"L". | Read `render_overlay_grid` + `volumes_from_seg`; skip plotting details. |
| 5 | 14:45–16:00 (75 min) | `backend/app/services/scoring.py` + `backend/app/services/extraction.py` | (1) How is the feature order enforced? (2) How is ICV resolved for later visits? (3) When is risk hidden? | Trace a manual-volume visit from `VisitInput` to `stage`/`risk` output. | Read `ScoringService.analyze` + `_build`; skip fusion if needed. |
| 6 | 16:15–17:30 (75 min) | `ml/src/agreement.py` + `ml/tests/test_agreement.py` + `ml/reports/` agreement-related files | (1) What does Bland–Altman measure? (2) Which file is FastSurfer vs recon-all? (3) Why does `main()` fail? | Write the missing `per_structure = {...}` line in your notes (do not edit). | Read `main`, `write_csv`, `bland_altman`; skip plotting. |
| 7 | 17:30–18:30 (60 min) | `02_DATA_PIPELINE_AND_MODEL_TRAINING.md` §8.2b/§11.1/§11.3 + `01_PROJECT_STRUCTURE.md` §4/§8 + saved CSVs | (1) Which model is prospective vs retrospective? (2) Which claims are unsupported by saved CSVs? (3) What is the documented extraction→model contract? | Make a discrepancy list: doc claim → CSV value → verdict. | Read only the sections that mention stage/survival/fusion numbers. |

**Skip rules.** If you fall behind on Day 1, skip Block 7 (Ansart detail) and read only its abstract. If you fall behind on Day 2, skip Block 5 (backend scoring) and Block 7; protect Blocks 1–4, which are the leakage/pairing/orientation core.

---

# Deliverable 2 — What the paper can be about

## RQ1 — Does FastSurfer volumetry preserve the ADNI-trained model's performance?

**Claim.** The deployed pipeline replaces FreeSurfer volumes with FastSurfer volumes at inference. The stage and survival models were trained on ADNI FreeSurfer-derived volumes; the size of the resulting domain shift, and whether it changes clinical decisions, is unknown.

**Evidence already available (VERIFIED/READ).**

- FastSurfer seg-only on 13 OASIS-2 scans: **13/13 successful**, median **400.7 s**, max **455.9 s** (`extraction_results.csv`).
- ICV proxy from MaskVol: docs report **r = 0.984**, leave-one-out mean absolute error **3.12%**, worst **9.42%** (`ml/README.md`, `icv_proxy_v1.json`; I did not rerun the calibration).
- Perturbation sensitivity, not real FastSurfer-vs-FreeSurfer pairs:
  - Hippocampus −20%: stage accuracy **58.84%** (from 67.61%); +20%: **69.96%**.
  - Entorhinal ±20%: small changes; survival C-index essentially unchanged.
  - ICV random error 9.4%: stage accuracy **66.80%**; survival C **0.7734** (from 0.7809).
- No paired FreeSurfer/FastSurfer volumes exist yet. `agreement.py` now runs (2.3) and the paired data is the Monday step (2.9); the existing MaskVol→eTIV calibration is a proxy check, not agreement.

**Experiments still needed.**

1. Use the **13 OASIS-2 T1s already segmented by FastSurfer in Colab** (extend to 30 if time allows); do not re-segment.
2. Run `recon-all` on the **same T1s** on the lab PC (Monday), then `agreement.py` for bias / 95% LoA / MAPE / r per structure.
3. Score the shipped stage and survival models twice — FreeSurfer volumes vs FastSurfer volumes — normalising each by its own head-size measure (FreeSurfer `eTIV` vs the calibrated `MaskVol` proxy).
4. Report paired Δaccuracy, Δmacro-F1, ΔC-index and decision agreement (stage unchanged; risk band unchanged), with subject-level bootstrap CIs.
5. Interim fallback if `recon-all` slips: report only the MaskVol→eTIV calibration (r 0.984, LOO 3.12%), explicitly labelled a **proxy** check, not agreement.

**Effort.** 2–3 days now that the code runs: one lab session of `recon-all`, then analysis/writing. (Earlier estimate of 7–10 days assumed both pipelines had to be set up from scratch.)

**Novelty.** **Low–moderate.** FastSurfer-based morphometry and classification already exist (e.g. 2026 *Brain Sciences* 3-class CN/MCI/AD with FastSurfer, macro-F1 0.705; 2026 arXiv benchmark of fast parcellations). I found no direct study of **replacing FreeSurfer with FastSurfer at inference for an ADNI-trained survival model**, but adjacent work is close. Ansart et al. also found T1 MRI alone weak for MCI→AD prediction (pp. 11–12), so this is a measurement/deployment study, not a claim that MRI improves prediction. Do not claim a new method; claim a deployment/validation contribution.

**Main reviewer objection.** "This is an engineering validation with a small paired sample; FastSurfer entorhinal is a voxel count, not a FreeSurfer surface volume, so the comparison is not apples-to-apples."

**Venue type.** MICCAI workshop / IEEE CBMS short paper, or a thesis chapter. Not a standalone top-tier methods paper.

---

## RQ2 — Does a baseline-only survival model beat trivial and clinical baselines?

**Claim.** Under a subject-level split, a baseline-only Cox model predicts CDR increase at 1/2/3 years substantially better than "everyone stays stable" and better than MMSE alone; the gain is attributable to the combination of cognitive and volumetric features.

**Evidence already available (VERIFIED/READ).**

- Test C-index **0.781** (95% CI **0.748–0.817**); time AUC **0.848 / 0.820 / 0.868** at 1/2/3 y; Brier skill **0.117 / 0.183 / 0.366** (`survival_test_results.csv`).
- CV C-index **0.738 ± 0.028** (CoxPH), with RSF/GBS close (`survival_cv_summary.csv`).
- Cohort: 2,150 subjects / 779 events; test 446 / 154 events.
- Leakage evidence: shuffled labels **0.514**; CDR + follow-up diagnosis leak **0.951** (`leakage_demo.csv`).
- Ansart et al. show that most <3-year MCI→AD models do not beat the constant "everyone stays stable" prediction (pp. 16–17); this is the trivial baseline that must be reported.

**Experiments still needed.**

1. Same split, same horizons: KM/always-stable, MMSE-only Cox, demographics-only Cox, volumes-only Cox, combined Cox.
2. Subject-level bootstrap CIs for C-index and time AUC.
3. Calibration: Brier score and calibration curve at each horizon.
4. Decision-curve analysis for a clinically plausible threshold range.

**Effort.** 3–5 days.

**Novelty.** **Low.** ADNI survival/conversion models with Cox/RSF and SHAP are already published (2023 *Brain Informatics*; 2024 *PLOS One*; 2026 *PLOS One*; 2026 *GeroScience*). Ansart et al.'s stable-baseline rule (pp. 16–17) is the evaluation standard; the contribution is rigorous evaluation and baseline comparison, not a new model.

**Main reviewer objection.** "Yet another ADNI survival model; C-index 0.781 is in line with the literature; no external validation."

**Venue type.** Thesis chapter, local/national conference, or a benchmarking/validation paper. Not a strong standalone novelty claim.

---

## RQ3 — How far does the ADNI stage model transport to OASIS-2 through the same FastSurfer pipeline?

**Claim.** The ADNI-trained 3-class stage model can be applied to OASIS-2 scans processed by FastSurfer, and the performance drop quantifies the cross-cohort/protocol shift; ADNI2 exclusion and ADNI1/3 protocol differences are measurable sources of that shift.

**Evidence already available (VERIFIED/READ).**

- OASIS-2 baseline (binary pair task, not the shipped stage model): pooled OOF ROC-AUC **70.21%**, accuracy **77.38%**, precision **33.33%**, sensitivity **35.14%**, specificity **85.87%** (`baseline_oasis2_pooled_oof_metrics.csv`).
- OASIS-2: 149 subjects / 221 pairs, evaluated by **group-aware 5-fold CV** (no held-out test), 44–45 pairs and 7–8 conversions per fold (`oasis2_cv.csv`, notebook 07).
- FastSurfer extraction works on OASIS-2 scans (13/13), but there is no cross-cohort stage evaluation.
- Stage model test is ADNI-only (598 subjects / 1,951 visits), with ADNI2 550 rows.

**Experiments still needed.**

1. Run FastSurfer on OASIS-2 test scans (or reuse the 13 extraction outputs; ideally all 30 test subjects).
2. Map OASIS group/CDR to the same 3-class target (document the mapping; do not silently merge "converted" and "dementia", and do not treat the retrospective "converted" label as a current-visit stage).
3. Score the ADNI stage model; report accuracy/macro-F1/ROC-AUC with CIs; recalibrate on OASIS train only if you have one.
4. Compare ADNI1 vs ADNI2 vs ADNI3 test performance to show protocol shift.

**Effort.** 8–12 days (compute + label harmonisation + analysis).

**Novelty.** **Low–moderate.** External validation is valued, but OASIS-2 is small and already used by the base paper, and Ghiasi et al. explicitly name ADNI/AIBL validation as future work (p. 22). FastSurfer-based cross-cohort work is adjacent to 2026 papers. The novel part would be the **same-pipeline** comparison and label harmonisation, not the dataset or the direction.

**Main reviewer objection.** "OASIS-2 has 150 subjects; the label definitions differ (CDR vs group); FastSurfer entorhinal offset; no ground truth for a 3-class stage."

**Venue type.** Full paper if the external validation is strong (IEEE JBHI / Computers in Biology and Medicine level); otherwise a thesis chapter.

## Ranking and recommendation

| Rank | RQ | Model-level novelty | Effort | Risk | Best use |
|---|---|---|---|---|---|
| 1 | **RQ2** — prospective survival ladder, with E8 measured (null, §2.11) | **Low–moderate** (the model core) | 3–5 d (E8 done) | Low | Primary chapter: the prospective penalty and the redundancy test |
| 2 | **RQ1** — FastSurfer vs FreeSurfer at inference (domain shift on the *same* model) | Low–moderate | 2–3 d | Medium (paired data) | Second chapter: does the model survive the segmentation swap |
| 3 | **RQ3** — ADNI→OASIS transport | Low–moderate | 8–12 d | High (labels, small n) | Optional external-validation chapter |

**Recommendation.** Make **RQ2** the primary empirical chapter — it is the model-level claim, it has paired numbers and CIs, and E8 is now done. **RQ1** becomes the second chapter: the same model, scored with FreeSurfer vs FastSurfer volumes, which is a domain-shift result about the model rather than a segmentation-tool paper. Do **not** spend the remaining time on a new algorithm, and do not re-open E8 looking for a gain: the null is explained by shared inputs (§2.11). Spend the remaining time on the paired FreeSurfer run and on writing the ladder.

**Novelty target: intermediate, and it must be a modelling claim, not an app claim.** The app, the overlay and the PDF are deliverables, not novelty. A panel will ask "what is new in the model?" — so the contribution has to be a statement about how the model is **formulated, compared and evaluated**, backed by paired numbers from this cohort.

**The model-level claim to make, in one sentence:**

> On one ADNI cohort, with one feature set and one subject-level split, the same progression outcome is modelled under three increasing amounts of future information — concurrent stage, retrospective interval change, and prospective time-to-event — and the **paired gap between them quantifies the prospective penalty**; the ablation ladder then attributes what remains to cognition versus MRI.

This is a *temporal-information ladder*, not a new estimator. It is defensible at intermediate level because it is falsifiable, already computed, and directly answers the question every ADNI conversion paper avoids: how much of the reported performance needed information that does not exist at prediction time.

**What already supports it (paired, same cohort/split where stated):**

1. **Prospective penalty, measured.** Retrospective interval model (16 features) test ROC-AUC **82.46%**; the same model with baseline-only features **66.1%**; **16.3 points** of its discrimination is follow-up information (notebook 09). Prospective survival on baseline-only features reaches C-index **0.781** (95% CI 0.748–0.817) with time AUC **0.848 / 0.820 / 0.868** (notebook 15, `survival_test_results.csv`).
2. **Where the signal is, rung by rung.** LogReg 0.616 → 0.620 (ns) → **0.658** (CI excludes 0) → **0.807** (CI excludes 0); GBM 0.592 → 0.590 (ns) → 0.611 (ns) → 0.785. MRI at baseline adds significantly for one model family and **not** for the other; follow-up deltas add for both (notebook 13, `ablation_ladder.csv`).
3. **Rate-of-change features do not buy anything over raw deltas.** OASIS paired comparisons: mean **−0.4 AUC points**, 0/6 intervals excluding zero; eTIV/ASF **+1.3 points**, 0/6 excluding zero, against ~1.1 expected by chance (notebook 08).
4. **The evaluation itself is the control.** Random vs group split 0.839 vs 0.789; shuffled labels 0.514; adding follow-up CDR 0.951 (notebook 12). Without this the ladder above would be uninterpretable.

**E8 is now run, and it is a clean null (see §2.11).** Out-of-fold stage probabilities were fed into the Cox model under nested 5-fold CV, scored against the same Cox on seven features with the same folds and alpha grid: pooled out-of-fold C-index **0.737 vs 0.737**, ΔC **−0.000** (95% CI −0.003 … +0.002, p = 0.93), time AUC at 1/2/3 y unchanged (0.742 / 0.795 / 0.807 both).

The reason is structural, and it is the sentence to write in the thesis: **the stage head consumes the same seven baseline features as the Cox model**, so P(stage) is a near-deterministic recoding of the Cox inputs — there is no new information for the risk head to exploit. The correct conclusion is therefore *not* "the heads are complementary"; it is **the heads are redundant given the shared input set**, and a second head can only add value by bringing new inputs or a different label horizon. So the model-level contribution remains the temporal-information ladder, and E8 is supporting evidence (a measured redundancy), not the novelty itself. Do not claim a stacked two-head gain.

**What not to claim:** a new architecture, SOTA on ADNI, "first" survival/conversion model, or novelty in SHAP/explainability — Ghiasi et al. already report SHAP (pp. 18–20), and survival + SHAP on ADNI is published. Do not lead with "we built an end-to-end system"; lead with the prospective penalty and the ladder, and let the system be the vehicle.

---

# Deliverable 3 — Comparing with previous work

## 3a. Comparison table

| Study | Year | Dataset | Subjects | Visits | Task | Input features | Split method | Test size | Metric | Value | CI | Source |
|---|---|---:|---:|---:|---|---|---|---:|---|---:|---|---|
| Ghiasi et al. | 2026 | OASIS-2 | 150 | 373 | 3-class classification of visits using a **subject-level retrospective group label** (without dementia / with dementia / converted) | Demographics (age, sex, EDUC, SES), MMSE, nWBV, eTIV, ASF, visit, MR delay, engineered temporal; **CDR excluded** | 80/20 subject-level; 5-fold group CV on train; **SMOTE+Tomek on train only** | **30 subjects / 76 visits** (15 F/15 M; 35+41 visits); 12 converted | SVC ROC-AUC | **89.1%** | Not reported | p. 13, Table 2; pp. 17, 21 |
| Ghiasi et al. | 2026 | OASIS-2 | 150 | 373 | same | same | same | same | SVC accuracy | **68.4%** | Not reported | p. 13, Table 2 |
| Ghiasi et al. | 2026 | OASIS-2 | 150 | 373 | same | same | same | same | LGBM accuracy | **69.7%** | Not reported | p. 13, Table 2 |
| Yagis et al. | 2021 | OASIS-1 (OASIS-200, OASIS-34, OASIS-random), ADNI-2, PPMI, Versilia | 200 OASIS-200; 200 ADNI; 200 PPMI; 34 Versilia; 10×OASIS-34 subsets | Baseline T1; 8 entropy-selected axial slices/subject | 2D CNN (VGG16-v1/v2, ResNet-18) AD vs HC and PD vs HC; **leakage benchmark** | 8 axial MRI slices, 224×224 | Nested 10-fold CV: **subject-level vs slice-level** | No held-out test (outer CV folds) | Mean slice-level accuracy; subject-vs-slice inflation | **30% OASIS / 29% ADNI / 48% PPMI / 55% Versilia** | Not reported | pp. 1, 3–4, 10; Table 4 |
| Ansart et al. | 2021 | **172 articles identified; 111 fully read; 234 experiments; 120 in performance model** | n/a | n/a | Systematic quantitative review of MCI→AD prediction | n/a | n/a | n/a | Methodological synthesis; mixed-effects model of AUC | **26.5% of articles use test set in training; 7.3% of experiments lack a test set; <3-year predictions not better than always-stable** | n/a | pp. 1, 3, 10, 14, 16–17; Table 1; *Med Image Anal* 67:101848 (2021); page numbers refer to the medRxiv preprint |
| AlzTrack stage v3 | 2026 | ADNI (ADNI1/2/3/4) | 2,991 | 9,756 | 3-class CDR-based stage (Normal / MCI / AD-consistent) | 3 normalized volumes + MMSE + age + sex + education (7) | Subject-level holdout; 5-fold group CV on train | 598 subjects / 1,951 visits | Accuracy | **67.61%** | **64.58–70.54** | `cross_sectional_test_metrics_ci.csv` |
| AlzTrack stage v3 | 2026 | ADNI | 2,991 | 9,756 | same | same | same | same | Macro-F1 | **67.04%** | **63.73–69.92** | same |
| AlzTrack stage v3 | 2026 | ADNI | 2,991 | 9,756 | same | same | same | same | Macro-AUC-OVR | **84.86%** | **82.80–86.78** | same |
| AlzTrack survival v1 | 2026 | ADNI (ADNI1/2/3/4) | 2,150 | 2,150 (one row/subject) | Time to CDR increase (1/2/3 y) | Baseline normalized volumes + MMSE + age + sex + education (7) | Subject-level dev/test; 5-fold CV on dev | 446 subjects / 154 events | C-index | **0.781** | **0.748–0.817** | `survival_test_results.csv` |
| AlzTrack survival v1 | 2026 | ADNI | 2,150 | 2,150 | same | same | same | same | Time AUC 1/2/3 y | **0.848 / 0.820 / 0.868** | Not in CSV | same |
| AlzTrack fusion v2 **(pre-fix pairing)** | 2026 | ADNI (no ADNI2/ADNIGO) | 1,239 | 4,435 pairs | Retrospective interval: did CDR increase between two visits? | 16 baseline + delta + rate + interval features | Subject-level holdout | 888 pairs / 184 positives | ROC-AUC | **82.46%** | Not in CSV | `fusion_adni_operating_point.csv` |
| AlzTrack fusion v2 **(pre-fix pairing)** | 2026 | ADNI (no ADNI2/ADNIGO) | 1,239 | 4,435 pairs | same | same | same | same | Sensitivity / specificity at 0.2664 | **59.78 / 85.65%** | Not in CSV | same |
| AlzTrack baseline-only (prospective) | 2026 | ADNI (same pre-fix split) | 993 | 3,547 pairs | Retrospective interval, baseline-only features | MMSE, demographics, 3 baseline volumes (7) | Same train/val folds | 888 pairs | ROC-AUC | **66.1%** (notebook 09); GBM rung 3 **0.611**, not significant vs demographics (notebook 13) | Not in CSV | `09_fusion_model.ipynb`, `ablation_ladder.csv` |
| AlzTrack OASIS baseline | 2026 | OASIS-2 | 149 | 221 pairs | Binary pair: did conversion happen between visits? | nWBV, MMSE, age, sex, education | Group CV; pooled OOF | 221 pairs (OOF) | ROC-AUC | **70.21%** | Not in CSV | `baseline_oasis2_pooled_oof_metrics.csv` |

**Read the table carefully:** the AlzTrack rows are **three different tasks and three different cohorts**. Do not put them in one leaderboard.

## 3b. Comparability labels

| Comparison | Label | Reason |
|---|---|---|
| Ghiasi 2026 vs AlzTrack stage v3 | **PARTIAL** | Both are 3-class dementia-status tasks, but Ghiasi's "converted" is a **subject-level retrospective group label** (the 37 visits of 14 converters, including pre-diagnosis visits), while AlzTrack uses **concurrent ADNI CDR** (0 / 0.5 / ≥1); different cohorts, features, and test sizes (30 subjects/76 visits vs 598/1,951). |
| Ghiasi 2026 vs AlzTrack OASIS baseline | **NOT COMPARABLE** | AlzTrack's OASIS baseline is a **binary pair** conversion model; Ghiasi is **3-class visit classification using a retrospective group label**. |
| Ghiasi 2026 vs AlzTrack survival v1 | **NOT COMPARABLE** | Different task (time-to-event vs 3-class status), different cohort, different metric. |
| Ghiasi 2026 vs AlzTrack fusion v2 | **NOT COMPARABLE** | Fusion is a retrospective interval classification; Ghiasi is cross-sectional/visit status. |
| Yagis 2021 vs AlzTrack | **NOT COMPARABLE** | Yagis is a leakage-methodology study on 2D CNN slices for **AD vs HC**, not MCI→AD conversion; AlzTrack is tabular visit-level. It supports the **principle**, not a metric comparison. |
| Ansart 2021 vs AlzTrack | **NOT COMPARABLE** | Systematic review; no single model/dataset. Use it for evaluation rules and the "stable baseline" warning. |
| AlzTrack stage vs survival vs fusion | **NOT COMPARABLE to each other** | Different targets, cohorts, and horizons. |

## 3c. Where AlzTrack is genuinely stronger (verified only)

| Strength | Evidence | Label |
|---|---|---|
| **Subject-level splits with zero overlap** | Stage: 598 test / 2,393 train subjects, overlap **0**; pair: 246 / 993, overlap **0**; survival: dev/test overlap **0** | VERIFIED |
| **Larger stage test set than the base paper** | 598 subjects / 1,951 visits vs 30 subjects / 76 visits | VERIFIED |
| **Survival C-index with a bootstrap CI** | 0.781 (0.748–0.817) | VERIFIED |
| **Stage metrics with subject-level CIs** | accuracy 0.6761 (0.6458–0.7054), macro-F1 0.6704 (0.6373–0.6992), macro-AUC-OVR 0.8486 (0.8280–0.8678); `cross_sectional_test_metrics_ci.csv`, 1,000 resamples | VERIFIED |
| **Time-dependent AUC and Brier skill** | AUC 0.848/0.820/0.868; Brier skill 0.117/0.183/0.366 | VERIFIED |
| **Explicit leakage demonstration** | Random vs group 0.839 vs 0.789; shuffled labels 0.514; CDR leak 0.951 | VERIFIED |
| **ICV sensitivity analysis** | Random 9.4% error changes stage accuracy by −0.8 pp and survival C by −0.0075; systematic +10% changes stage accuracy by −3.4 pp, survival C stable | VERIFIED |
| **Measured extraction runtime** | 13/13 scans, median 400.7 s, max 455.9 s | VERIFIED |
| **Reproducible artifacts with a test-set flag guard** | `survival_test_scored.flag`; saved CSVs | VERIFIED |
| **End-to-end app + overlay + PDF** | Code exists; app not run in this audit | READ |

## 3d. Where AlzTrack is weaker or equal

| Weakness | Evidence | Label |
|---|---|---|
| **ADNI2 excluded from the pair/fusion model** | 3,425 ADNI2 pairs, 0 baseline volumes; final pair table has 0 ADNI2 rows. **Code fixed** (§2.1); saved artifacts still pre-fix | VERIFIED |
| **Cohort inconsistency across models** | Stage includes 2,546 ADNI2 rows; survival 665 ADNI2 subjects; fusion 0 | VERIFIED |
| **No external validation of the shipped models** | OASIS baseline is a different binary pair model; no ADNI→OASIS stage/survival run | READ |
| **No stage ablation isolating MRI** | No stage MMSE-only vs +volumes table | READ |
| **Fusion sensitivity at shipped threshold** | 59.78% at 0.2664; 42.93% at 0.5 | VERIFIED |
| **No FastSurfer-vs-FreeSurfer agreement yet** | `agreement.py` fixed and tested, but no `recon-all` outputs exist; Monday lab-PC step (§2.9) | VERIFIED |
| **Stage model selected on a 0.1 pp CV margin** | XGBoost 83.3 vs LightGBM 83.2, no paired test (notebook 10) | VERIFIED |
| **Extraction schema is now tested** | `test_extraction_schema.py` locks keys/units and the one-sided guard | VERIFIED |
| **Base paper framing is wrong in the proposal** | Proposal pp. 1–2 vs base paper pp. 1, 7, 11, 13, 17, 21–22 | READ |
| **No algorithmic novelty** | Survival + SHAP + FastSurfer + subject-level splits all exist; the base paper already reports SHAP/sex-stratified results (pp. 18–21) and names ADNI validation as future work (p. 22). The model-level contribution is the **temporal-information ladder** + E8, not a new estimator | READ (full text + search) |

## 3e. Fair experiments that could show real improvement

**Rule for all experiments:** fix the metric, split, and decision rule **before** running; score the test set once; report CIs; never choose the threshold after seeing the test labels. Use the existing subject-level splits where possible.

| # | Experiment | Fixed metric / rule | Trivial or clinical baseline | n | Artifact / script | What would count as a real gain |
|---|---|---|---|---|---|---|
| E1 | Stage: MMSE-only → +demographics → +volumes | Macro-F1 and macro-AUC-OVR; subject-level bootstrap CI; same 598-subject test | Always-MCI (47.82% accuracy, macro-F1 ≈ 0.216); MMSE-only | 1,951 visits | New `ml/src/stage_ablation.py`; reuse `adni_cross_sectional_*.csv` | +≥5 pp macro-F1 over MMSE-only with non-overlapping CI |
| E2 | Survival: KM/always-stable → MMSE-only → +demographics → +volumes | C-index and time AUC at 1/2/3 y; bootstrap CI; same 446-subject test | KM (C = 0.5); MMSE-only Cox | 446 subjects / 154 events | New `ml/src/survival_ablation.py`; reuse `survival_table.csv` | C-index ≥0.75 and time AUC ≥0.80 with CI excluding 0.5 |
| E3 | FastSurfer vs FreeSurfer at inference | Paired Δaccuracy, Δmacro-F1, ΔC-index; Bland–Altman; 30–50 paired subjects | FreeSurfer-trained model on FreeSurfer volumes (reference) | 30–50 | Fix `agreement.py`; new `ml/src/fastsurfer_impact.py` | ΔC-index ≥ −0.02 and stage agreement ≥85% |
| E4 | Fusion operating points | Report sensitivity/specificity/PPV/NPV at 0.5, 0.2664, sensitivity≥85%; decision curve | Always-stable (sensitivity 0, specificity 100) | 888 pairs / 184 positives | `ml/scripts/evaluate_fusion_operating_point.py` (exists per README) | A threshold with sensitivity ≥80% and specificity ≥70%, pre-specified |
| E5 | Cross-cohort stage transport | Accuracy/macro-F1/ROC-AUC with CI; calibration slope/intercept | OASIS majority class; ADNI-trained model without recalibration | 30 OASIS test subjects | New `ml/src/oasis_stage_validation.py` | ROC-AUC ≥0.70 with CI, and calibration slope 0.8–1.2 after recalibration |
| E6 | Stage calibration | Multiclass Brier score; reliability curve; ECE | Uncalibrated XGBoost | 1,951 visits | New `ml/src/stage_calibration.py` | Brier skill >0 and calibration curve close to diagonal |
| E7 | ADNI2 recovery | Rerun pair model with baseline volumes merged/selected; compare C-index/AUC on the same split | Current ADNI1/3/4-only pair model | 635 ADNI2 subjects recover | Rebuild `adni_pairs.csv` / `adni_features.csv` | C-index/AUC change with CI; cohort flow table |
| **E8** | **Stage-conditioned survival (stacked two-head model)** — **RUN 2026-12-04** | C-index and time AUC 1/2/3 y; paired bootstrap vs the current Cox; nested CV so stage probabilities are out-of-fold | Current Cox on 7 baseline features | 1,704 dev subjects / 625 events (test not read) | `ml/src/train_survival_stacked.py` | **Null: ΔC −0.000 (95% CI −0.003 … +0.002, p = 0.93); AUC unchanged. Heads are redundant given the same 7 inputs → supporting result, not novelty** |

## 3f. Tables and figures, tied to scripts

| Item | Content | Producing script / artifact | Status |
|---|---|---|---|
| Table 1 | Cohort flow: ADNI subjects/pairs by protocol, exclusions (ADNI2 v01, missing volumes) | New `ml/src/cohort_flow.py` (does not exist) | Missing |
| Table 2 | Stage metrics + per-class recall + bootstrap CI | `cross_sectional_test_metrics.csv`, `cross_sectional_per_class_recall.csv`, `cross_sectional_test_metrics_ci.csv` (`stage_metrics_ci.py`) | Exists, with subject-level CIs |
| Table 3 | Survival metrics + CI + Brier skill | `survival_test_results.csv` | Exists |
| Table 4 | Fusion operating points (0.5 / f1_tuned / sensitivity-targeted) | `fusion_adni_test_metrics.csv`; `evaluate_fusion_operating_point.py` | Exists |
| Table 5 | Comparison with Ghiasi/Yagis/Ansart (3a) | Manual table; no script | This audit |
| Figure 1 | Leakage demo: random vs group vs shuffled | `leakage_demo.py` → `leakage_demo.png` | Exists |
| Figure 2 | Ablation ladder with CIs | `ablation_ladder.py` → `ablation_ladder.png` / `.csv` | Exists |
| Figure 3 | ICV sensitivity (stage and survival) | `icv_sensitivity.py` → `icv_sensitivity_*.csv` | Exists |
| Figure 4 | Structure offsets (hippocampus/ventricles/entorhinal) | `icv_sensitivity.py survival structures` / `cross structures` → `structure_offsets_*.csv` | Exists |
| Figure 5 | ROI overlay (coronal/axial/sagittal) | `overlay.py`; `scripts/make_results_gallery.py` | Exists; L/R fixed, regenerate the gallery and eyeball it |
| Figure 6 | Bland–Altman FastSurfer vs recon-all | `agreement.py` | Runs; blocked only on Monday's `recon-all` data (§2.9) |
| Figure 7 | Stage calibration / reliability | `ablation_reliability.png` (pair task); stage calibration missing | Partial |
| Figure 8 | Cohort flow diagram | New `cohort_flow.py` | Missing |

---

# End

## The 5 most urgent actions

1. **ADNI2 pairing loss — FIXED in code, artifacts pending.** `labeling.build_pairs` selects the first visit with a complete baseline; notebook 04 uses it; notebook 05's pinned 4,435 is gone; `test_labeling.py` covers the regression. Measured: **6,765 pairs / 2,004 subjects** vs 4,448 / 1,239, with ADNI2 (635 subjects) and ADNIGO (116) restored. **Still to do:** re-run 04 → 05 → 07 → 09, survival, `progression_reference_v1.json`, and regenerate the PDF. Until then every fusion/pair number in the report is pre-fix.
2. **Overlay L/R and `agreement.py` NameError — FIXED.** Coronal/axial panels are mirrored for radiological display with `R`/`L` unchanged; `_orient_slice` + `VIEW_FLIP_H` are tested. `agreement.main()` now builds `per_structure`, and an end-to-end test runs it on synthetic subjects. Owed: open one real overlay PNG and confirm the labels visually.
3. **One-sided volume + extraction schema — FIXED.** A structure with one of two labels returns `None` and names the absent label; the backend reports that reason; `test_extraction_schema.py` locks the DKT ids, mm³ unit, backend-mapped keys and the one-sided case.
4. **Age policy and numbers — FIXED.** Age is an error only outside 18–110 and a **warning** outside the trained 50–104, so the visit scores with an out-of-range flag (matches the "flag and allow" design). Docs now quote the saved CSVs and the suites actually run: 67.61/0.670/0.849, 888/246, no OASIS holdout, **87 ML + 70 backend tests**.
5. **Base-paper framing — audit fixed; the proposal PDF is not.** The proposal still says "MCI-to-Alzheimer's conversion prediction"; Ghiasi et al. is a **3-class classification of visits using a subject-level retrospective group label** on OASIS-2, with SHAP and sex-stratified results (pp. 18–21) and ADNI/AIBL named as future work (p. 22). Rewrite the introduction as "adopt the leakage-free evaluation discipline for a different task and a deployed system"; do not claim explainability or ADNI application as new. Editing the proposal PDF is a manual step outside this repository.

**What is left, in order:** (a) rebuild the pair artifacts and the fusion/interval head, then regenerate the report; (b) Monday lab-PC `recon-all` on 10–15 paired subjects → `agreement.py` (§2.9); (c) add stage and survival ablations with CIs (E1/E2) — these are the two tables a reviewer will ask for; (d) visually confirm one overlay.

## What to ask your supervisor

1. Which task should the thesis claim as its primary contribution: **3-class stage**, **retrospective interval**, or **prospective survival**? The three have different cohorts and metrics; the paper cannot treat them as one leaderboard.
2. Is the fusion/interval model part of the contribution, or only a baseline? If it is part of the contribution, the ADNI2 exclusion must be fixed before submission.
3. What is the acceptable clinical operating point: higher sensitivity (catch progressors, more false alarms) or higher specificity? This decides the fusion threshold and how the results are framed.
4. Can we get a FreeSurfer licence and 10–15 `recon-all` runs, or should the agreement study be dropped and stated as a limitation?
5. Is OASIS-2 external validation required for the thesis, or is the protocol-level baseline comparison enough?
6. What is the defence date and the page limit? The two-day plan assumes you can spend ~16 hours on reading before writing.
7. Will the panel accept a **model-evaluation** contribution (the temporal-information ladder) rather than a new algorithm? The literature search says no single model here is strongly novel, but the paired prospective-vs-retrospective gap and the ablation ladder are a defensible intermediate claim. Note that E8 was run and returned a null (§2.11), so it is supporting evidence, not the novelty. Confirm the framing before writing.

## What I could not verify

- I **did** run both suites in the follow-up pass: **87 ML passed**, **70 backend passed**. I did not run the app end to end.
- I did **not** retrain or rescore any model. All model numbers are **READ** from saved CSVs, and the pair rebuild was measured read-only without overwriting artifacts.
- I did **not** run FastSurfer or FreeSurfer; no `recon-all` output exists. `agreement.py` is fixed and its `main()` path is tested on synthetic data, but no real agreement number exists.
- I did **not** visually inspect the 29 pages of `AlzTrack_Simplified_Results_Report.pdf`, or the re-oriented overlay PNG.
- I did **not** read the full `02_DATA_PIPELINE_AND_MODEL_TRAINING.md`, the backend routers/models, or the frontend source.
- I did **not** verify the proposal's bibliography against the cited papers.
- I did **not** verify ADNI/OASIS data-use compliance beyond the repository contents.
- I did **not** run the web app end to end.
- I did **not** confirm whether the `v01` volumes can be recovered from another ADNI table; the fix is proposed, not implemented.
- I read all three base-paper main texts, but I did **not** read their reference lists/appendices line by line, and I did **not** run the literature search as a systematic review; the novelty judgement is based on the full papers plus targeted searches and may miss papers.

---

## Appendix — verification log (commands run, aggregate results only)

| Check | Command / method | Result |
|---|---|---|
| ADNI2 `v01` volume coverage | pandas `groupby` on `adni_clean.csv` | 1,029 `v01` rows; CDR 1,029; hippocampus 0; ICV 0 |
| ADNI2 pair coverage | pandas on `adni_pairs.csv` | 3,425 pairs / 743 subjects; baseline `v01` 3,425; baseline volumes 0 |
| Final pair cohort | pandas on `adni_features.csv` + protocol map | ADNI1 3,548; ADNI3 868; ADNI4 19; ADNI2 0 |
| Stage cohort | pandas on `adni_cross_sectional_*.csv` | 9,756 rows / 2,991 subjects; test 1,951 / 598; ADNI2 test 550 |
| Survival cohort | pandas on `survival_table.csv` | 2,150 subjects / 779 events; test 446 / 154; ADNI2 test 147 |
| Split overlap | set intersection of RIDs | Stage 0; pair 0; survival 0 |
| Overlay orientation | synthetic NIfTI + `nib.as_closest_canonical` | axcodes `('R','A','S')`; coronal/axial column 0 = left |
| Age policy | `validate_visit_inputs(age=40)` | Warning: outside trained 50–104 (error only outside 18–110) |
| One-sided volume | `volumes_from_seg` on a label-17-only NIfTI | `Hippocampus = 8.0`; `_missing` lists label 53 |
| Test counts | `pytest --collect-only -q` | 87 ML, 70 backend |
| Extraction runtime | pandas on `extraction_results.csv` | 13 rows, 13 ok, median 400.7 s, max 455.9 s |
| Base-paper reading | `pdftotext -layout` page extraction | Ghiasi 25/25 pp; Yagis 10/10 main-text pp; Ansart 20/20 main-text pp — READ |
| `agreement.py` NameError | static inspection, then end-to-end test | Was: `per_structure` used at line 212, never assigned. Now: `main()` writes CSV + PNG on 3 synthetic subjects |
| ML suite (this pass) | `cd ml && pytest tests -q` | **87 passed** in 10.4 s |
| Backend suite (this pass) | `cd backend && pytest tests -q` | **70 passed** in 22.6 s |
| Pairing recovery (this pass) | `build_pairs` + `build_features` on `adni_clean.csv`, read-only | 8,945 pairs / 2,150 subjects → **6,765 / 2,004** after filters; ADNI2 1,839 / 635; ADNIGO 447 / 116; 18.3% positive |
| One-sided volume (this pass) | `volumes_from_seg` on a label-17-only NIfTI | `Hippocampus = None`; `_missing` names label 53 |
| Age policy (this pass) | `validate_visit_inputs(age=40)` and `(age=12)` | 40 → ok with warning; 12 → error |
| Overlay orientation (this pass) | `_orient_slice` / `VIEW_FLIP_H` | coronal + axial mirrored; sagittal unchanged |
| Stage test CIs (this pass) | `python stage_metrics_ci.py` from `ml/src` | 0.6761 [0.6458, 0.7054]; F1 0.6704 [0.6373, 0.6992]; AUC 0.8486 [0.8280, 0.8678]; point estimates match the saved table; 1,000/1,000 resamples usable |
| Number audit (this pass) | `python ml/scripts/audit_brief_numbers.py` | 683 tokens: 681 matched, 2 unmatched (both in the §10 "earlier table" note) |
| Survival split + horizons (this pass) | `test_train_survival.py` | old roles preserved; unseen draw 2/2 per event stratum; a non-estimable horizon is NaN and named |
| Fusion test AUC CI (audit review) | frozen `fusion_adni_v2.joblib` re-scored on `adni_test.csv`; 1,000 subject-level bootstrap draws | 0.8246 [0.7825, 0.8647]; 1,000/1,000 usable; CV 0.795 lies inside the interval |
| `interval_years` stand-alone AUC (audit review) | `roc_auc_score` on `adni_features.csv` and the split files | all pairs 0.6051; train/val 0.6131; test 0.5730 |
| ICV plausibility (audit review) | pandas on `adni_clean.csv` (9,952 non-null of 14,370) | 633 outside 1.0-1.8M; 116 > 2.5M; 1 < 0.5M; 82 subjects affected; 4,418 null |
| Same-day visits (audit review) | `groupby(['RID','EXAMDATE_x'])` on `adni_clean.csv` | 192 date groups with 2 visits (192 extra rows) |
| Artifact load under 3.11 (audit review) | `joblib.load` of all 7 `.joblib` files in `.venv311` | all loaded; classes as expected (load only, no scoring comparison) |
| Notebook JSON integrity (audit review) | re-serialise + `compile()` each code cell | round-trip byte-identical; 0 syntax errors in edited notebooks |

## Audit-list review (6 December 2026)

Every item in the supplied list was checked against the code, the stored notebook outputs and the data tables. **CONFIRMED** = the code/data shows it. **NOT PRESENT** = the mechanism exists in code but not in this run's data. **PARTLY** = the claim is directionally right but a detail is wrong. Fixes in this pass are text, docstring or a guard only: **no model was retrained, no artifact or data table was regenerated**, so every headline number still describes the pre-fix pair table.

### A. Could change results or break things

| Item | Verdict | Evidence |
|---|---|---|
| Python version mismatch | **PARTLY** | Notebooks 01-09 and 11-14 are 3.14.2; **10 and 15 are 3.11.9** (not only 15); 16 has no `language_info`. All seven joblibs load under `.venv311`. `fusion_adni_v2` and `baseline_oasis2_v1` were pickled under 3.14, `cross_sectional_adni_v3` and `survival_adni_v1` under 3.11. Load compatibility is checked; identical scores under 3.11 were not. |
| Double class-weighting (nb10) | **CONFIRMED, fixed** | `cross_val_predict(..., params={"sample_weight": ...} if HAS_XGB else None)` and `final_model.fit(..., sample_weight=...)` were gated on installation, not on the shipped model. Now gated on `shipped_model_name == "XGBoost"`. No numeric change, because XGBoost shipped. |
| Old pair table in 07/09 | **CONFIRMED** | `adni_pairs.csv` is 10,007 pairs / 2,257 subjects; `adni_features.csv` is 4,435 / 1,239. Notebook 04's 6,765 / 2,004 is the **pre-filter** count of the corrected build, so 6,765-vs-4,435 is not the like-for-like comparison; the post-filter count must be regenerated. |
| ICV outliers | **CONFIRMED, narrower than stated** | 9,952 non-null ICVs: 633 outside 1.0-1.8M, 116 above 2.5M, one at 427,250, 4,418 null; 82 subjects affected. Notebook 02 only warns on <= 0, and `normalize_volumes` does not clip. Not clipped here: that would change `*_norm`, `*_delta` and every model number. |
| Very short intervals | **NOT PRESENT in ADNI** | Minimum baseline-to-follow-up gap is 91 days (minimum `interval_years` 0.249); 782 pairs are under one year; largest rates are 0.074 (ventricles) and 18.4 (MMSE). `min_gap_days=0` still allows it in principle. |
| `interval_years` importance on ADNI | **CONFIRMED unchecked; now measured** | Stand-alone AUC 0.613 on train/val, 0.605 on all pairs, 0.573 on test. Time exposure carries real signal; notebook 08's 50.1% check only covered OASIS-2. |
| Calibration not subject-aware (nb09) | **CONFIRMED** | The OOF calibrated scores use `CalibratedClassifierCV(..., cv=4)`, a plain 4-fold split; the outer folds are group-aware and the final calibrator uses them, but the thresholds are chosen on the non-group OOF scores. Threshold values are therefore mildly optimistic. Not changed: it would move the shipped thresholds. |
| nb04 `prev_cols` cannot answer its question | **CONFIRMED** | The hand list has 101 names, not 128/105, and contains no `followup_DX*`. Cell relabelled as a historical, incomplete list. |
| `df.replace([-4, -1, ...])` | **CONFIRMED as written** | Applied to the whole frame before dedup. Whether any other column uses -1/-4 legitimately cannot be settled without the ADNI codebook; unchanged, because narrowing it would alter the data. |
| Two label implementations | **CONFIRMED** | 03 builds pairs inline (first row = baseline); 04 uses `labeling.build_pairs`. Passing OASIS-2's integer `Visit` to `build_pairs` would parse it as nanoseconds (ordering survives; dates become 1970). Now warned in `labeling.py`. |

### B. Stale or contradictory text (all confirmed and corrected)

- nb04: "pair count should equal rows - subjects" contradicted the `<=` assertion (the correct invariant is an upper bound); the duplicate `## 2. Sanity checks` heading was deleted; the blank Summary is now auto-generated from the actual tables.
- nb05: the "reproduce 4,435 / 1,239" and "a handful fewer than 4,435" text is stale; the interval filter drops **0** pairs on the current table. The "buckets under 30 rows (n=39)" example was self-contradictory and is corrected.
- nb06: "ADNI's 11" features is now 16 (11 before the rate-feature revision); "unlike ADNI's 44.3%" no longer pins a count that depends on the pair table.
- nb07: the 4,435 / 1,239 sentence now points at the counts printed at run time.
- `features.py::filter_complete_cases` docstring and the `labeling.py` header are corrected; `FeatureConfig` now **raises** when both `date_col` and `interval_days_col` are set.

### C. Method caveats

- `check_missingness_bias` does not exclude small buckets (only `check_missingness_by_group` does) and tests volumes only: **confirmed** in code; diagnostic, left unchanged.
- `check_missingness_by_group` drops rows with a missing protocol value: **confirmed** (groupby default). Those columns are non-null in 12,404 / 14,370 cleaned rows.
- Per-visit ICV normalisation: **confirmed**; follow-up volume is divided by follow-up ICV, so ICV noise enters every delta.
- OASIS SES: **confirmed**; filled with the dataset median before any split, and OAS2_0002 has 2.0 on all three visits.
- Age precision: **confirmed**; `AGE = EXAMYEAR - PTDOBYY`, so +/-1 year.
- Date ties: **reachable**; 192 RID/date groups hold two visits, and `sort_values` on one column is not a stable tie-break.
- Label definition, CDR 3 cannot convert, long follow-up weighting, 0.5 -> MCI: **confirmed** in `build_pairs` / `cdr_to_stage`.
- Rows lost before labelling: **confirmed**; 14,254 rows dropped for missing RID/CDGLOBAL in notebook 02.
- Selection bias 14.5% -> 13.4% AD: **confirmed** (all labelled visits vs the complete-case cross-sectional table).
- Pooled OOF AUC in nb08: **confirmed**; five fold models' scores are pooled, so scales are not strictly comparable.
- No ADNI test CIs: **stage fixed earlier** (bootstrap table); fusion now bootstrapped read-only at 0.8246 [0.7825, 0.8647], which contains the 0.795 CV value, so test > CV is not significant. Baseline-only 0.661 vs CV 0.616 is the same picture.
- nb10 selection fragility: **confirmed**; XGBoost 83.3 vs LightGBM 83.2 (0.1pp), and the 0.45 MCI threshold gives Normal recall 49.5% against a 49.8% cap, so a 10.3-point cap would have shipped it. Not changed: it would change what ships.
- Survival: the fold-2 "time must be smaller" warning is in the **stored output**, already fixed by the per-horizon guard in `evaluate()`; outputs are stale. Test 446 = 246 pair-test subjects + 200 unseen subjects, by design. The CDR >= 1 subgroup has 14 events and is skipped.
- nb14: **partly wrong**; `fastsurfer_command` uses `os.path.join`, so Linux/Docker separators are fine. The real fragility is the relative `FastSurfer` directory (cwd-dependent).
- nb16: `_training_frame_for` exists, prints its choice, and prefers filenames containing "train"; which CSV each schema used was not re-run (that would rewrite the schemas).

### D. Results (confirmed, not bugs)

Male vs female AUC 79.8 vs 86.2; sensitivity gap 17.4pp at 0.5 and 12.2pp at the F1 threshold. Fusion test 82.5 needs the second visit; baseline-only is 66.1. No OASIS-2 configuration beats all-negative accuracy (best 79.2 vs 83.3), and LightGBM AUC is 54.0, near chance.

### E. Checked and fine

OASIS `Group` never reaches the models (`assemble_feature_vector` selects explicit columns; `oasis2_features.csv` has 9 columns). The interval filter drops 0 pairs on the 16-feature ADNI table (minimum gap 91 days).

### New findings not on the list

1. **`cross_sectional_model_selection.csv` is stale.** Dated 21 Sep, before the shipped notebook/model (4 Nov), and it disagrees with notebook 10's own output: CSV 0.8235 (LightGBM) / 0.8360 (XGBoost) vs notebook 0.832 / 0.833, with different best parameters. Do not cite that CSV for the shipped stage model.
2. **`fusion_adni_model_selection.csv` has no writer in the repo.** Dated 19 Nov (after notebook 09's 26 Sep artefacts) and reports 0.779 / 0.788 vs the notebook's 0.795 / 0.800. The defence brief cites the CSV, so its model-selection table does not match the notebook's current run. Provenance unresolved.
3. **Fusion test-vs-CV gap is inside the bootstrap interval** (0.8246 [0.7825, 0.8647] vs CV 0.795), so it should not be described as a test-set jump.

### Still open after this review

Pair-artefact rebuild (04 -> 05 -> 07 -> 09, survival, `progression_reference_v1.json`); ICV clipping decision; group-aware calibration split; the -1/-4 sentinel audit against the ADNI codebook; re-running notebooks 04/05/07/10 to refresh outputs after these text edits; re-running 15 for the fixed horizon guard; a permanent fusion CI report file.
