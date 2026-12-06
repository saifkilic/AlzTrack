# AlzTrack — Execution Plan (A to Z, Compressed)

This is an aggressive, compressed version of the 24-week academic timeline, built around actually working fast rather than the calendar pace a course schedule assumes. It targets roughly **36 focused days** of real work across two people, not 24 weeks of part-time effort. Treat the day numbers as a target to push toward, not a hard deadline to panic over — the callout boxes below mark which parts genuinely cannot be rushed no matter how hard you push, and which parts are just a matter of focused hours.

---

## Revision note (read this if you're comparing against an earlier version of this plan)

Three things changed since the first draft, all worth naming honestly rather than quietly absorbing:

1. **ADNI's data packaging was not what the plan assumed.** ADNI now ships `ADNIMERGE2` as an R source package of ~200 separate `.rda` tables, not a single downloadable CSV. Rebuilding a usable merged table (converting `.rda` files, hunting volumetric field codes through `DATADIC`, handling the four different FreeSurfer-era `UCSFFSX*` tables, discovering WholeBrain is only present in 50/28,858 rows) was an unplanned ~1.5-2 day sub-project inserted into Phase 1. It's done.
2. **The 2D fallback classifier was descoped** (future work). It was the weakest model, needed a whole second stack (PyTorch, Grad-CAM, slice-level splitting), and re-created the slice-leakage risk the project criticizes. Its old phase (3c) is replaced by an evaluation-depth phase, because the panel will judge the modelling and evaluation most closely.
3. **Volumes are now extracted from the uploaded scan with FastSurfer**, instead of being assumed to come from the clinician. This adds a feature-availability audit, a train-serve agreement check, a GPU requirement, and a demo-day plan that does not depend on live extraction. Manual volume entry stays as a fallback.
4. **Status has moved well past this plan's last revision (2026-11-12).** Phases 3, 3b, 3c and 4 are complete; the binary fusion model was evaluated and then replaced by a prospective survival model; progression percentiles and an ICV proxy were added; Phase 5's backend scaffold (FastAPI app, DB models, Alembic migration, job worker, API tests) is in place. The checkboxes below now reflect what is actually built, and the running-total table at the end is the current status.

---

## Read this first: what can and cannot be compressed

**Cannot be compressed, no matter how much time you throw at it:**
- Waiting for ADNI/OASIS-2 data-use approval (you already have this — good, this was your biggest fixed-cost risk and it's already cleared).
- Actual model training wall-clock time (a LightGBM run takes minutes; that part is fine. But repeated tuning cycles still take real iterations, not effort-of-will).
- **Extraction runtime per scan.** FastSurfer is much faster than FreeSurfer, but still takes real minutes to about an hour per scan depending on mode and hardware, and much longer without a GPU. **Measure it yourself in Phase 3b; do not trust published figures.** FreeSurfer `recon-all`, used only for the agreement check on a small subset, takes hours per scan, so start those runs early and leave them going in the background.
- **GPU access.** If your own machine has none, arrange a university lab machine, Kaggle, Colab or a cloud instance in Phase 0, not in week 5.
- Learning curve on tools you haven't used before (nibabel, FastAPI, SHAP, FastSurfer's container setup) — budget real hours for "figuring this out," not zero.
- **Data-source surprises.** The ADNIMERGE2 situation is the concrete example: you cannot schedule around a vendor restructuring their export format. Keep some slack for this class of problem generally.

**Genuinely compressible with focused effort:**
- Requirements docs, architecture diagrams, boilerplate scaffolding — this is mostly typing and decisions, not discovery.
- Repeated small iteration loops (EDA, cleaning, feature engineering) — naturally fast once you're in flow.
- Frontend screens once the API contract is settled — building 8 React pages against a stable, working backend is a few focused days, especially split across two people.

---

## Phase 0 — Setup (Day 0, a few hours)

- [ ] Scaffold the repository exactly per `01_PROJECT_STRUCTURE.md`.
- [ ] Set up Python venv, install `ml/requirements.txt`.
- [ ] Set up Docker + docker-compose skeleton (`db` service only for now, empty `api`/`worker`).
- [ ] Install ITK-SNAP or MRIcroGL for manual scan viewing.
- [ ] Confirm both of you can run `docker-compose up` and reach Postgres.
- [ ] **Sort out GPU access for extraction** (own GPU, university lab, Kaggle/Colab, or cloud credit). Write down where extraction will run for development and where for the demo.

## Phase 1 — Data gathering & first look (Days 1-3, +1.5-2 unplanned) — ✅ DONE

*Academic equivalent: "Weeks 1-4, dataset access & preparation."*

**Day 1**
- [x] Finish downloading OASIS-2 (Parts 1 & 2), organize under `ml/data/raw/oasis2/`.
- [x] Navigate LONI IDA, download the ADNI data package.
- [x] Load both tabular files in a notebook, run `.head()`/`.info()`/`.describe()`.

**Unplanned: ADNIMERGE2 reconstruction (~1.5-2 days)**
- [x] Convert the needed `.rda` tables to CSV with `pyreadr` (REGISTRY, PTDEMOG, MMSE, CDR, DXSUM, UCSFFSX×4, DATADIC).
- [x] Find real volumetric field codes via `DATADIC` (`ST29SV`/`ST88SV` hippocampus, `ST37SV`/`ST96SV` ventricles, `ST24CV`/`ST83CV` entorhinal, `ST10CV` ICV).
- [x] Build `ADNIMERGE_lite.csv` keyed on RID + VISCODE; confirm WholeBrain is unusable (50/28,858 rows) and drop it.

**Day 2-3**
- [x] Load raw OASIS-2 scans with `nibabel`, plot middle slices, confirm they look like brains.
- [x] Full EDA checklist on both datasets: subject/visit counts, missingness, age range (ADNI 50-104, OASIS-2 60-98 → union 50-104 for the backend `.env`).
- [x] **Checkpoint passed**: both datasets independently loaded and inspected before any pipeline code was written.

## Phase 2 — Cleaning, labeling, features, leakage-free split (Days 4-8) — ✅ DONE

*Academic equivalent: part of "Weeks 4-9."*

- [x] Cleaning → `ml/data/interim/{adni,oasis2}_clean.csv`.
- [x] `labeling.py` logic: baseline→follow-up pairs, CDR/CDGLOBAL excluded after label derivation. **Also caught and closed a second leak the original plan didn't anticipate**: `followup_DIAGNOSIS` and 26 `followup_DX*` columns, which encode the same progression the label describes.
- [x] `features.py`: `FeatureConfig` per dataset, ICV normalization (with `already_normalized` handling for OASIS-2's pre-normalized nWBV), deltas, demographics. Promoted from notebook to module. The original promotion reproduced the inline run exactly (4,435 pairs / 1,239 subjects); that assert now compares against the current pairs table, because the baseline fix below deliberately changes the count.
- [x] `splitting.py` + `test_splitting.py`: group-aware splits, 7 passing tests **including one that deliberately constructs a leaky split and proves the detector raises on it**.
- [x] Frozen held-out test set created: `adni_test.csv` (**888 pairs / 246 subjects**, 20.7% converted). OASIS-2 has **no** held-out set by design — its numbers come from the 5-fold group CV in `oasis2_cv.csv` (44–45 pairs and 7–8 conversions per fold).
- [x] **Pairing fix (post-audit):** the baseline is now the first visit with a complete baseline, not the first dated visit. On `adni_clean.csv` this keeps **6,765 usable pairs / 2,004 subjects** instead of 4,448 / 1,239, and brings ADNI2 (635 subjects) and ADNIGO (116) back into the pair cohort. Code and tests are updated; the saved pair/fusion artifacts still use the old pairing until notebooks 04→05→07→09 are re-run.

**Current position: Phase 2 complete. (Later phases are now further along — see the status in each phase and the running-total table at the end.)**

**Split the team here**: one person continues on the tabular pipeline (Phase 3) while the other starts the extraction branch (Phase 3b) — genuinely independent tracks per the architecture, no reason to serialize them.

## Phase 3 — Baseline reproduction + fusion model training (Days 9-15)

*Academic equivalent: "Weeks 6-15, baseline + fusion training." Compression target: 7 days. This phase has the least compressible sub-part (tuning cycles), so it gets the most relative slack of any phase in this plan.*

- [x] Days 9-10: Ghiasi et al. protocol-level baseline on OASIS-2 (SVC + LightGBM) reproduced — `baseline_oasis2_v1`, CV ROC-AUC 0.702, ~37 converting pairs (report the nested-CV figure, not the best-of-grid one).
- [x] **Day 9-10 gate: feature-availability audit result from Phase 3b arrives here.** Result: hippocampus, ventricles and entorhinal are produced; **ICV is not** (seg-only). Handled by the MaskVol proxy rather than by dropping ICV (every volume feature is normalised by it) — see pipeline doc 11.3.
- [x] Days 11-13: ADNI fusion model trained (logistic baseline → LightGBM/XGBoost), calibrated, threshold-tuned, SHAP-explained; shipped-artifact test ROC-AUC **82.5%**, precision 52.1% / sensitivity 59.8% / specificity 85.7% at threshold 0.2664. Framing resolved: its label is retrospective ("did progression already happen"), so it is served as an explicitly labelled **interval judgement** (`interval_progression`), and the survival model below remains the forward risk.
- [x] Day 14: Separate cross-sectional stage model trained — shipped version `cross_sectional_adni_v3` (XGBoost, MCI weight 1.5x), test macro-AUC-OVR **0.849** (accuracy 67.61%, macro-F1 0.670).
- [x] Day 15: Full cross-validated evaluation pass saved to `ml/reports/`.
- [x] **Added after evaluation (not in the original plan):** prospective survival model `train_survival.py` → `survival_adni_v1` (CoxPH ridge; CV C-index 0.738, test C-index 0.781, 95% CI 0.748–0.817; 1/2/3-year AUC 0.848/0.820/0.868). Replaces fusion at inference. Progression percentiles (`progression_reference_v1.json`) were added in the same pass.

**Checkpoint**: do not proceed to explainability/export until the leakage-free numbers look sane. A model that reproduces Ghiasi et al.'s ballpark on OASIS-2 is your evidence the pipeline itself is correct before you trust the ADNI numbers.

## Phase 3b — Volume extraction branch (Days 9-16, parallel with Phase 3)

*Academic equivalent: "Weeks 10-16, segmentation & ROI overlay." Runs in parallel, doesn't block Phase 3 except for the day 9-10 audit.*

- [x] Days 9-10: FastSurfer 2.7.0 seg-only running (Colab T4). Measured runtime recorded; full mode was not benchmarked because the feature set does not need surfaces.
- [x] Feature-availability audit (`02_...md` Section 11.1): hippocampus (labels 17/53), lateral ventricles (4/43) and entorhinal DKT (1006/2006) produced; **ICV/eTIV not produced by seg-only**; entorhinal is a voxel count, not a surface volume. Reported to the tabular track before training was finalised.
- [x] Days 11-13: Extraction run on **13 OASIS-2 first-visit scans, 13/13 successful**, median **400.7 s** per scan (max 455.9 s); volumes plausible against the ADNI range; results in `ml/reports/extraction_results.csv`. (That batch predates the overlay generator; overlays are produced on new uploads.)
- [x] ROI overlay: `ml/src/overlay.py` renders a 6-panel coronal/axial/sagittal PNG from the same segmentation (hippocampus, lateral ventricles, entorhinal) with masks, contours, orientation markers and the measured volumes; the worker writes it to `UPLOAD_DIR/visit_<id>/roi_overlay.png` and `GET /visits/{id}/overlay` serves it. 5 unit + 4 backend tests.
- [x] ICV solution instead of `recon-all` first: `icv_proxy_v1.json` fitted against OASIS eTIV (r 0.984, LOO error 3.12%, worst 9.42%), with out-of-range extrapolation flagged.
- [ ] FreeSurfer `recon-all` background runs on 10–15 subjects — **not done**. This is the one remaining Phase 3b/3c item (the real FastSurfer-vs-FreeSurfer agreement check).
- [x] Days 14-16: Wrapped as `ml/src/extraction.py` with the CLI + helpers the worker calls (`fastsurfer_command`, `scan_summary`, `estimate_icv`); `backend/app/services/extraction.py` wraps it for the job queue. Measured runtime feeds `EXTRACTION_TIMEOUT_SECONDS=7200`.
- [x] `dcm2niix` DICOM conversion — the worker converts a zipped DICOM series (or a single `.dcm`) during the extraction job, then checks the result is a 3D volume. Requires `dcm2niix` on the worker's PATH.
- [x] `test_extraction_schema.py` — written. Locks the DKT label pairs, the mm³ unit, the keys the backend maps and the one-sided-hemisphere guard, alongside the runtime `scoring.py` schema checks.

## Phase 3c — Evaluation depth & extraction agreement (Days 16-19, follows 3 and 3b)

*Replaces the old 2D-fallback phase. The freed time goes to the part your ML panelist will care about most. Track A (tabular) does the first three items; Track B (extraction) does the last.*

- [x] Day 16: **Leakage demonstration** (`leakage_demo.py` → `reports/leakage_demo.csv/png`): random 0.839 vs group 0.789 on ADNI; shuffled labels 0.514; OASIS-2 no-CDR 0.640 vs with-CDR 0.634.
- [x] Day 17: **Ablation ladder** (`ablation_ladder.py`): LogReg 0.616 → 0.620 → 0.658 → 0.807 with subject-level bootstrap CIs; GBM ladder saved too. Converter counts recorded next to every metric.
- [x] Day 18: **Calibration** (reliability curve, Brier score, isotonic inside training folds); diagnosis-based secondary label (`11_adas_faq_cdrsb_coverage_check.ipynb`); per-FreeSurfer-version robustness. Modelling decisions frozen.
- [x] Day 19: **Held-out test sets scored once** (fusion v2, survival v1, stage v3) with a flag-file guard on the survival test. Results in `ml/reports/*_test_*.csv`.
- [x] Extra (Track B substitute): **ICV sensitivity** and **per-structure offset** checks on the final models (`icv_sensitivity_*.csv`, `structure_offsets_*.csv`), plus a 13-scan OASIS cross-cohort chain check. The Bland–Altman FastSurfer-vs-FreeSurfer agreement plot is still missing.
- [ ] **Start arranging a 20-minute conversation with one clinician** (neurologist, psychiatrist, or radiologist). One real piece of feedback on the workflow is worth more than another model tweak. It can happen any time before Day 34.

## Phase 4 — Explainability & model export (Days 20-21)

- [x] Day 20: SHAP integration, saved plots and importances for the fusion and stage models (`*_shap_importance.csv/png`).
- [x] Day 21: Exported `baseline_oasis2_v1`, `fusion_adni_v2`, `cross_sectional_adni_v3` and `survival_adni_v1`, each with a schema sidecar including `training_ranges`; `freeze_models.py smoke` loads each artifact and scores a real row; `backend/scripts/try_scoring.py` scores a two-visit example end to end.

**Checkpoint: end of the ML core.** By Day 21 you should have working, evaluated, leakage-free models (baseline, fusion, cross-sectional), a measured extraction pipeline, and a written-down agreement result, entirely independent of any web application code.

## Phase 5 — Backend: API and database (Days 21-25)

*Academic equivalent: "Weeks 16-20." Compression target: 4-5 days — mostly boilerplate plus real decisions about the schema, which you already made in `01_PROJECT_STRUCTURE.md`.*

- [x] Day 21-22: FastAPI app (`app/main.py`), 7 DB models including `VisitFeatures.volume_source`, and Alembic (`alembic/env.py` + `versions/0001_initial.py`). Verified: `alembic upgrade head` creates all tables on SQLite; app imports with 9 routes.
- [x] Day 23: Auth (register/login/me, argon2 + HMAC bearer tokens, `get_current_user`) and patient create/list/get. Not yet: password reset, roles beyond admin/clinician.
- [x] Day 24: Scan upload — NIfTI/MGZ/Analyze, single `.dcm`, or zipped DICOM series (validated against the shared format registry, stored, queued) — and the job table with `queued → processing → done/failed`; polling worker (`python -m app.worker.job_runner`) that converts DICOM with `dcm2niix` and calls the extraction wrapper; manual volume entry endpoint that skips extraction and accepts a measured ICV or `mask_vol_mm3` for the proxy. Uploads are size-capped (`MAX_UPLOAD_BYTES`, zips included), a lone Analyze half (`.img` or `.hdr`) is rejected, and per-visit work directories are removed after each job (with a startup prune for crashed workers).
- [x] Day 25: `scoring.py` loads the real exported artifacts and scores through the API, with schema validation, ICV resolution and two-visit progression. Routing follows `01_PROJECT_STRUCTURE.md` §4 (stage + survival risk + progression), and unsupported input is rejected with the manual-entry offer.
- [x] Tests: `backend/tests/test_api.py` + `test_scoring.py` + `test_explain.py` — **70 passing**.
- [x] ROI overlay: generated in the extraction job, stored under `UPLOAD_DIR` (survives work-dir cleanup) and served by `GET /visits/{id}/overlay`.
- [ ] Still missing for Phase 5 to be called finished: run against a real PostgreSQL instance (the `FOR UPDATE SKIP LOCKED` claim is only exercised in code), `Dockerfile`, and `docker/docker-compose.yml` (`api`, `worker`, `db`).

## Phase 6 — Web application (Days 24-31, overlapping with tail of Phase 5)

*Academic equivalent: "Weeks 18-26." Compression target: ~7-8 days across two people, once the API contract is stable.*

- [ ] Days 24-26: Dashboard, Patient List, Patient Profile.
- [ ] Days 26-28: New Visit (scan upload **or** manual volume entry), MRI Analysis Workspace (extraction overlay).
- [ ] Days 28-30: AI Risk Assessment screen (showing whether volumes were extracted or manually entered), Longitudinal Comparison, Doctor Review.
- [ ] Day 31: Wire status polling so the frontend correctly reflects `processing` → `ready` / `failed` given the real extraction runtime from Phase 3b. This is the point where extraction time becomes visible in the UI for the first time, and the polling/loading state must handle it gracefully, not assume instant results.

## Phase 7 — Reporting, input validation, demo preparation, integration (Days 31-34)

- [ ] Day 31-32: PDF report generation, wire it to a real patient's stored visit history.
- [ ] Day 32-33: Implement the input-validation layers from `02_DATA_PIPELINE_AND_MODEL_TRAINING.md` Section 12 — file-format rejection with manual-entry offer, age-range flagging, extraction sanity check, volume range check. Test deliberately with a non-MRI file, an out-of-range age, a flat single-image upload (must be rejected cleanly), and a deliberately corrupted scan (must end as `failed`, not scored).
- [ ] Day 33: **Demo preparation.** Choose 3-4 OASIS-2 subjects with 2-3 visits each (one stable, one progressing, one borderline). Run extraction on all their scans **in advance** and store the results so the demo can load them instantly. Keep the job logs. Record a screen capture of one full live extraction as a backup.
- [ ] Day 34: Full end-to-end run: create patient → first visit (cross-sectional result) → second visit (conversion-risk result) → a flat-image upload (rejected, manual entry offered) → doctor review → PDF report. Fix whatever breaks.

## Phase 8 — Testing, refinement, documentation (Days 34-36)

*Academic equivalent: "Weeks 27-32." Compression target: 3 days for a demo-scale system — this is where real slack should live, don't compress it as aggressively as the earlier phases.*

- [ ] Day 34-35: Fix integration bugs found in Phase 7's end-to-end run. Run the full test suite (`cd ml && pytest tests/ -v`) one more time — leakage, features, labeling, extraction schema — before considering the ML side "done." Hold the clinician conversation if it has not happened yet.
- [ ] Day 35: Update the proposal/technical docs to match what was actually built (some details always drift during implementation — reconcile them, don't let the docs go stale). Change "deployable" to "prototype" wherever it appears.
- [ ] Day 36: Rehearse the defense demo end to end, including the **fallback ladder**: (1) pre-processed results (main demo), (2) one real extraction job showing `processing` in the background, (3) manual volume entry if extraction fails, (4) the recorded screen capture if everything breaks. Never depend on a single live step. Questions most likely to be asked live, all of which you have real answers for: (1) garbage-input rejection, (2) first-visit vs. second-visit behavior, (3) why extraction is asynchronous and why the demo scans are pre-processed, (4) how leakage is prevented — and the test that proves the detector actually fires, plus the random-vs-group split figure, (5) what the ablation ladder shows about the MRI's real contribution, (6) how much FastSurfer volumes differ from the FreeSurfer volumes the model was trained on.

---

## Running total

| Phase | Academic estimate | Compressed target | Status |
|---|---|---|---|
| 0. Setup | — | a few hours | ✅ done (GPU access item added) |
| 1. Data gathering & first look | ~4 weeks | 3 days | ✅ done |
| 1b. ADNIMERGE2 reconstruction *(unplanned)* | not in academic plan | +1.5-2 days | ✅ done |
| 2. Cleaning, labeling, features, split | part of above | 5 days | ✅ done |
| 3. Baseline + fusion training | ~10 weeks | 7 days | ✅ done (fusion evaluated; survival model shipped instead) |
| 3b. Volume extraction (parallel with 3) | ~7 weeks | parallel, no added time | ✅ done except the FreeSurfer agreement run |
| 3c. Evaluation depth & agreement check *(replaces 2D fallback)* | not in academic plan | 4 days | ✅ done except the Bland–Altman agreement run |
| 4. Explainability + export | part of above | 2 days | ✅ done |
| 5. Backend API | ~4 weeks | 5 days | ← current: app, models, migration, worker, tests done; Postgres + Docker left |
| 6. Web application | ~8 weeks | 8 days | not started |
| 7. Reporting + validation + demo prep + integration | ~4 weeks | 4 days | validation done; PDF + demo prep not started |
| 8. Testing + docs + rehearsal | ~5 weeks | 3 days | docs partially updated; rehearsal not started |
| **Total** | **~24 weeks** | **~36 focused days** | |

The plan is one day shorter than the previous ~37-day version: the 2D fallback's 5 days are replaced by 4 days of evaluation depth, while the extraction work runs inside the existing parallel track and demo preparation fits in Phase 7.

This remains genuinely aggressive — roughly a 4-5x compression versus the academic pace. It is achievable specifically because a large share of the academic timeline's length is part-time-schedule padding, not actual task difficulty, and because the two of you can run several tracks in parallel (tabular ML vs. extraction, backend vs. frontend) rather than serially.

**Where it will genuinely slip**, and what to protect: Phase 3 (tuning cycles can't be scheduled precisely), anything touching extraction runtime or GPU access, the feature-availability audit (if it forces a feature to be dropped, the tabular track must retrain), and the FreeSurfer background runs for the agreement check. Build in the expectation that those may spill a few days past target — and protect Phase 8's slack rather than eating it first, since that's your buffer between "the code works" and "we can demo it confidently."

**Cut order if you run out of time** (drop from the bottom): stretch features (search, audit log, admin) → PDF polish → the diagnosis-based secondary label → the size of the agreement subset. Do not cut: the leakage demonstration, the ablation ladder, calibration, the manual volume entry fallback, or pre-processed demo scans.
