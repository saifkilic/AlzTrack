# AlzTrack — Project Structure Guide

This document defines the complete repository layout, tech stack, and conventions for AlzTrack. It is written to be handed directly to a coding agent as the source of truth for how the project is organized. Follow this structure exactly unless a specific task instruction overrides it.

---

## Revision note

This version reflects three scope decisions made after the first draft:

1. **The 2D fallback classifier is descoped** (documented as future work). PyTorch, torchvision, and pytorch-grad-cam are no longer project dependencies. Flat or non-volumetric uploads are rejected with a clear message, and the clinician can enter volumes manually instead.
2. **Volumes are now extracted from the uploaded scan** rather than assumed to be supplied by the clinician. The former "segmentation" step is now a volume-extraction step (FastSurfer) that produces both the regional volumes the model needs and the ROI overlay, from the same scan. Manual volume entry is kept as a fallback.
3. **The shipped models changed after evaluation.** The binary ADNI "fusion" model (did progression already happen between two visits?) was evaluated and then superseded by a prospective survival model (CoxPH: how soon is this patient likely to progress, at 1/2/3-year horizons). The first-visit stage model is ADNI v3 (XGBoost, MCI class weight 1.5x). Two additions came out of the extraction audit: progression percentiles against ADNI stable patients, and an ICV proxy because FastSurfer seg-only emits no ICV. See pipeline doc sections 8.2b, 11.1 and 11.3.

---

## 1. One-line description

AlzTrack is a web application in which a clinician uploads a patient's volumetric T1 MRI scan and cognitive scores, gets AI-extracted brain volumes plus an AI-assisted current-stage classification and a 1/2/3-year risk of cognitive decline on every visit, sees how far the patient has progressed since baseline from the second visit onward, reviews the AI's evidence, and tracks the patient over time.

## 2. Finalized tech stack

| Layer | Choice | Notes |
|---|---|---|
| ML / data science | Python 3.11, pandas, scikit-learn, LightGBM/XGBoost, scikit-survival, SHAP, nibabel | Offline research pipeline, lives in `ml/`. All prediction models are tabular. Shipped: XGBoost stage classifier + CoxPH survival model. |
| Backend API | Python 3.11, FastAPI, SQLAlchemy | One language across API, worker, and scoring — no separate microservice needed |
| Database | PostgreSQL | Relational structure (patients → visits → predictions), JSONB for SHAP summaries |
| Background jobs | Postgres-backed job table + a polling worker process | No Redis needed at this scale; `SELECT ... FOR UPDATE SKIP LOCKED` pattern |
| Volume extraction + overlay | FastSurfer (containerized, GPU recommended), segmentation-only mode where the feature set allows. FreeSurfer is used offline as the reference tool for the agreement check. | Runs in the worker, not in the API request path. `dcm2niix` converts DICOM to NIfTI first. |
| Frontend | React.js | Dashboard, patient profile, MRI workspace, review UI |
| PDF reports | A Python PDF library (e.g. WeasyPrint or ReportLab) called from the backend | HTML template → PDF |
| Containerization | Docker + docker-compose | Services: `api`, `worker`, `db`; FastSurfer bundled into the worker image, which needs GPU passthrough (NVIDIA container toolkit) if a GPU is used |

Do not introduce Redis, Celery, MongoDB, or Node.js unless a later decision explicitly changes this table. These were deliberately evaluated and rejected for this project's scale (see project chat history / proposal Section 5, 7.2).

**On PyTorch**: FastSurfer uses PyTorch internally, but it ships as its own container image. The project's own `requirements.txt` files contain no `torch`, `torchvision`, or `grad-cam` dependency. If a 2D fallback classifier is ever added as future work, those would be reintroduced then.

## 3. Repository layout

```
alztrack/
├── ml/                          # Offline research pipeline — data prep, training, evaluation
│   ├── data/
│   │   ├── raw/                 # Never modified after download. Read-only in practice.
│   │   │   ├── adni/
│   │   │   │   ├── ADNIMERGE_lite.csv   # built from ADNIMERGE2's raw .rda tables (see pipeline doc 2.2)
│   │   │   │   └── ...                   # REGISTRY/MMSE/CDR/PTDEMOG/UCSFFSX*/DATADIC CSVs
│   │   │   └── oasis2/
│   │   │       ├── demographics.csv
│   │   │       └── OAS2_XXXX_MRY/       # one folder per imaging session
│   │   ├── interim/              # Cleaned + labeled, not yet feature-engineered
│   │   │   ├── adni_clean.csv
│   │   │   ├── oasis2_clean.csv
│   │   │   ├── adni_pairs.csv
│   │   │   └── oasis2_pairs.csv
│   │   └── processed/            # Final model-ready tables and splits
│   │       ├── adni_features.csv
│   │       ├── oasis2_features.csv
│   │       ├── adni_train_val.csv / adni_test.csv
│   │       ├── oasis2_train_val.csv / oasis2_test.csv
│   │       └── extracted/                # FastSurfer/FreeSurfer outputs for OASIS-2 scans (masks, volumes, stats)
│   ├── notebooks/                # Exploratory work only — logic lives in src/, not here
│   │   ├── 01_eda_oasis2.ipynb
│   │   ├── 02_eda_adni.ipynb
│   │   ├── 03_labeling_oasis2.ipynb
│   │   ├── 04_labeling_adni.ipynb
│   │   ├── 05_features_adni.ipynb
│   │   ├── 06_features_oasis2.ipynb
│   │   ├── 07_splitting.ipynb
│   │   ├── 08_baseline_oasis2.ipynb          # Ghiasi et al. reproduction (pipeline doc 8.1)
│   │   ├── 09_fusion_model.ipynb              # ADNI binary fusion model, evaluated then superseded (8.2)
│   │   ├── 10_cross_sectional_model.ipynb     # stage model v1→v3 (8.3)
│   │   ├── 11_adas_faq_cdrsb_coverage_check.ipynb  # secondary-label coverage/robustness (9.4)
│   │   ├── 12_leakage_demo.ipynb              # thin wrapper over src/leakage_demo.py (9.2)
│   │   ├── 13_ablation_calibration.ipynb      # thin wrapper over src/ablation_ladder.py (9.3)
│   │   ├── 14_extraction_audit.ipynb          # extraction outputs vs ADNI ranges (11.1)
│   │   ├── 15_survival_model.ipynb            # thin wrapper over src/train_survival.py (8.2b)
│   │   └── 16_freeze_models_colab.ipynb       # Colab twin of src/freeze_models.py (13)
│   ├── src/
│   │   ├── __init__.py
│   │   ├── config.py             # empty stub: paths/constants still live in each script
│   │   ├── data_loading.py       # empty stub: loading is inline in notebooks/scripts
│   │   ├── labeling.py           # CDR → 3-class stage mapping (STAGE_ORDER) for the stage model
│   │   ├── features.py           # FeatureConfig (ADNI/OASIS-2), ICV normalization, deltas/rates, demographics
│   │   ├── splitting.py          # Group-aware, leakage-free split utilities + leak detector
│   │   ├── validation.py         # Clinical field, age, volume, feature-range and scan-file checks (shared with backend)
│   │   ├── progression.py        # %-change per structure vs ADNI stable-patient percentiles; reference builder
│   │   ├── extraction.py         # FastSurfer seg-only wrapper: scan → volumes (mm^3) + MaskVol proxies; ICV proxy helper
│   │   ├── overlay.py            # 6-panel ROI overlay PNG from T1 + segmentation (hippocampus, ventricles, entorhinal)
│   │   ├── icv_sensitivity.py    # How much ICV error moves stage/risk (held-out rows, no retraining)
│   │   ├── leakage_demo.py       # random vs group split, CDR ablation, shuffled labels
│   │   ├── ablation_ladder.py    # MMSE → demographics → volumes → deltas, with bootstrap CIs
│   │   ├── train_survival.py     # Prospective time-to-conversion (CoxPH / RSF / GB survival); ships survival_adni_v1
│   │   ├── train_survival_stacked.py  # E8: stage-conditioned Cox (stacked two-head), nested CV + paired bootstrap
│   │   ├── stage_imbalance.py    # SMOTE/Tomek vs class weights for the rare AD class (3-class stage model)
│   │   ├── stage_metrics_ci.py   # subject-level bootstrap CIs for the shipped stage model's frozen test metrics
│   │   ├── freeze_models.py      # Adds training_ranges to schemas, retrains the OASIS-2 baseline, smoke-loads artifacts
│   │   ├── train_baseline.py     # empty stub: OASIS-2 baseline is trained in notebook 08 / freeze_models.py
│   │   ├── train_fusion.py       # empty stub: fusion v2 is trained and evaluated in notebook 09
│   │   ├── evaluate.py           # empty stub: metrics live in the training modules
│   │   ├── explain.py            # empty stub: SHAP is computed in notebooks 09/10
│   │   └── segmentation.py       # empty stub (unused)
│   ├── models/                   # Serialized artifacts, versioned by filename
│   │   ├── cross_sectional_adni_v3.joblib # SHIPPED stage model (XGBoost) + _schema.json
│   │   ├── survival_adni_v1.joblib        # SHIPPED risk model (CoxPH) + _schema.json
│   │   ├── progression_reference_v1.json  # stable/progressed ADNI percentiles for progression.py
│   │   ├── baseline_oasis2_v1.joblib       # Ghiasi et al. protocol-level baseline + _schema.json
│   │   ├── fusion_adni_v2.joblib           # evaluated, NOT shipped (superseded by survival) + _schema.json
│   │   ├── cross_sectional_adni_v2.joblib  # previous stage model (kept for comparison) + _schema.json
│   │   └── cross_sectional_v1.joblib / fusion_adni_v1.joblib  # first versions, kept for the write-up
│   ├── reports/                  # Metrics tables, SHAP plots, calibration curves, agreement plots, figures
│   ├── tests/                    # 87 passing tests
│   │   ├── conftest.py           # puts ml/src on sys.path for all tests
│   │   ├── test_splitting.py     # group-aware splits + a test that proves the leak detector fires
│   │   ├── test_validation.py    # clinical ranges, scale-bug errors, flat-image and scan-format rules
│   │   ├── test_progression.py   # reference shape/monotonicity, interval guard, speed labels
│   │   ├── test_labeling.py      # stage labels + baseline-aware pair construction (ADNI2 regression)
│   │   ├── test_extraction_schema.py # extraction→model keys/units, one-sided hemisphere guard
│   │   ├── test_stage_metrics_ci.py  # point metrics, subject-level bootstrap, stage-loss handling
│   │   ├── test_train_survival.py    # old split roles + stratified unseen draw, horizon estimability
│   │   └── test_overlay.py       # slice selection, radiological L/R, PNG generation, NIfTI end-to-end
│   │                             # NOT yet written: test_features.py
│   ├── pytest.ini
│   ├── requirements.txt
│   └── README.md                 # How to run the ml pipeline end to end
│
├── backend/                      # FastAPI application (Phase 5, underway)
│   ├── app/
│   │   ├── main.py                # FastAPI app entrypoint (health + routers, size-cap middleware)
│   │   ├── config.py              # Env-driven Settings (pydantic-settings)
│   │   ├── middleware.py          # MaxBodySizeMiddleware: 413 from Content-Length before multipart parsing
│   │   ├── db/
│   │   │   ├── session.py         # engine + SessionLocal + get_session dependency
│   │   │   ├── base.py            # DeclarativeBase for models and Alembic
│   │   │   └── models.py          # User, Patient, Visit, VisitFeatures (volume_source), Prediction, Review, Job
│   │   ├── routers/
│   │   │   ├── auth.py            # register/login/me, argon2 + HMAC bearer tokens, get_current_user
│   │   │   ├── patients.py        # patient create/list/get
│   │   │   ├── visits.py          # manual visit, scan upload, detail, re-analyze, job status, ROI overlay PNG
│   │   │   └── reviews.py         # clinician review of a scored visit
│   │   ├── schemas/               # Pydantic request/response models: auth, patients, visits, reviews
│   │   ├── services/
│   │   │   ├── scoring.py         # Loads the shipped artifacts, validates schema, scores a visit
│   │   │   ├── extraction.py       # Worker-side conversion + FastSurfer + ROI overlay (scan → volumes + PNG)
│   │   │   ├── uploads.py          # save_upload(): streaming write enforcing MAX_UPLOAD_BYTES
│   │   │   └── validation.py       # Re-exports ml/src/validation.py (no second copy of the rules)
│   │   └── worker/
│   │       ├── job_runner.py       # python -m app.worker.job_runner (polls the jobs table)
│   │       └── tasks.py            # claim (FOR UPDATE SKIP LOCKED), extraction + analysis task bodies
│   ├── alembic/                    # alembic.ini + env.py + versions/0001_initial.py
│   ├── scripts/                    # check_oasis_scans.py, try_scoring.py (manual end-to-end checks)
│   ├── tests/                      # 70 passing tests (test_scoring.py, test_api.py, test_explain.py)
│   ├── requirements.txt
│   └── Dockerfile                  # NOT yet written (Phase 7)
│                                   # NOT yet written: services/pdf_report.py, routers/reports.py
│
├── frontend/                     # React application
│   ├── src/
│   │   ├── pages/
│   │   │   ├── Dashboard.jsx
│   │   │   ├── PatientList.jsx
│   │   │   ├── PatientProfile.jsx
│   │   │   ├── NewVisit.jsx          # scan upload OR manual volume entry
│   │   │   ├── MRIWorkspace.jsx
│   │   │   ├── RiskAssessment.jsx
│   │   │   ├── LongitudinalComparison.jsx
│   │   │   └── DoctorReview.jsx
│   │   ├── components/
│   │   ├── api/                    # Thin fetch/axios wrapper around backend REST endpoints
│   │   └── App.jsx
│   ├── package.json
│   └── Dockerfile
│
├── docker/
│   ├── docker-compose.yml
│   ├── backend.Dockerfile
│   └── worker.Dockerfile           # Includes FastSurfer + dcm2niix; GPU-enabled where available
│
├── docs/                          # This document, the pipeline doc, the execution plan, the proposal
│
└── .env.example
```

## 4. How `ml/` connects to `backend/`

This is the seam most likely to break silently, so it is written down explicitly:

- `ml/` produces versioned artifacts: `ml/models/cross_sectional_adni_v3.joblib` (stage), `survival_adni_v1.joblib` (risk), `progression_reference_v1.json` (progression percentiles) and `ml/icv_proxy_v1.json` (ICV from MaskVol), each model with a `*_schema.json` sidecar.
- Those exact files are what `backend/app/services/scoring.py` loads (`ScoringService.from_dir`). The OASIS-2 baseline and the fusion model are research artifacts and are not loaded by the app.
- The feature vector built at inference time in `backend/app/services/scoring.py` **must** use the exact same column order and preprocessing as `ml/src/features.py` produced during training. Do not reimplement feature engineering twice — import or port the same function, do not hand-write a second version in the backend.
- If a model is retrained and its feature schema changes, the version suffix must change (`_v2`), and `scoring.py` must validate the incoming feature vector's shape/columns against what the loaded model expects, failing loudly on mismatch rather than silently proceeding.
- **Extraction output is part of that contract.** `extraction.py` must emit volumes in the same names, units, and definitions as the model's training columns (ADNIMERGE schema). Only features the extraction step can actually produce at inference may be in the model's feature set (see pipeline doc Section 11, feature-availability audit). `scoring.py` enforces this at load time and on every score, and `test_extraction_schema.py` locks the contract (keys, mm³ units, both labels of each structure).
- **Volume provenance is stored.** Each visit's `VisitFeatures` records `volume_source` (`fastsurfer` or `manual`), shown in the UI and the PDF report, so a reviewer always knows whether numbers were extracted or typed in.
- **One scoring path, with history-dependent extras** (the binary fusion model was evaluated and then replaced by a survival model — pipeline doc 8.2b):
  1. Every visit with volumes (extracted or manual) → cross-sectional **stage** (Normal / MCI / Alzheimer's-consistent, probabilities, borderline flag when the top two are within 0.15, decision rule saved with the artifact).
  2. Visit 2 onward → **risk of a CDR increase within 1/2/3 years** (`1 - S(t)` from `survival_adni_v1`), plus fusion v2's **interval judgement** (did a CDR increase occur between baseline and this visit — retrospective, labelled as such, never presented as a forecast). The baseline visit reports none of these: no prior visit, no interval. Risk is hidden for Alzheimer's-consistent stage or a recorded CDR ≥ 1 (too few events to validate) and displayed to the nearest 5% because volume offsets move absolute risk more than ranking.
  3. Visit 2 onward → **progression** since baseline and since the previous visit: %-change per structure per year, percentile against ADNI stable patients, fastest-changing structure. Requires `visit_date` on both visits; intervals under 0.5 y are shown unranked.
- **ICV belongs to the patient.** The first visit's measured ICV (or the MaskVol proxy) is reused for every later visit; a later visit differing by more than 10% is flagged rather than normalised against a different denominator.
- **Input handling before scoring:**
  - Volumetric T1 scan — NIfTI/MGZ, an Analyze `.hdr`/`.img` pair, a single `.dcm`, or a `.zip` of a DICOM series — → converted to one 3D NIfTI (dcm2niix for DICOM) → extraction job → volumes → scoring. The accepted extensions live in one registry (`ml/src/validation.py` `SCAN_FORMATS`) that both the upload endpoint and the worker dispatch from. The same job also renders the ROI overlay (`ml/src/overlay.py`: coronal/axial/sagittal panels with hippocampus, ventricles and entorhinal masks plus the measured volumes) to `UPLOAD_DIR/visit_<id>/roi_overlay.png`, served by `GET /visits/{id}/overlay`; manual volume entries have no overlay.
  - Manually entered or CSV-uploaded volumes → skip extraction, go straight to scoring (`volume_source = manual`).
  - Flat image (JPEG/PNG) or non-volumetric file → rejected with a clear message that offers manual volume entry. There is no model for this case.
  - Extraction failed or produced implausible output → visit marked `failed` with the same manual-entry offer.

## 5. Environment variables (`.env.example`)

```
# Database
DATABASE_URL=postgresql+psycopg://alztrack:alztrack@db:5432/alztrack

# Backend
SECRET_KEY=change-me
ENVIRONMENT=development

# Model artifacts (names inside MODEL_DIR; bump the suffix when a schema changes)
MODEL_DIR=ml/models
CROSS_SECTIONAL_MODEL=cross_sectional_adni_v3
SURVIVAL_MODEL=survival_adni_v1
PROGRESSION_REFERENCE=progression_reference_v1
ICV_PROXY_PATH=ml/icv_proxy_v1.json

# Volume extraction (worker)
UPLOAD_DIR=backend/data/uploads
WORK_DIR=backend/data/jobs
WORK_DIR_MAX_AGE_HOURS=48             # stale per-visit work dirs pruned at worker startup
FASTSURFER_HOME=/opt/fastsurfer
EXTRACTION_MODE=seg_only          # seg-only FastSurfer: no ICV/eTIV, hence the proxy
EXTRACTION_USE_GPU=true
# Median measured runtime was ~400 s/scan on a Colab T4 (13 OASIS-2 scans).
# Set this to roughly 3x what you measure on your own hardware; do not copy a published figure.
EXTRACTION_TIMEOUT_SECONDS=7200
# FS_LICENSE=/opt/freesurfer/license.txt   # check whether the mode you use needs a FreeSurfer license file

# Model validation ranges — the union of ADNI (50-91 in the survival table, 52-96 stage)
# and OASIS-2 (60-98), as documented in EDA notebooks 01/02. Do not guess these.
MODEL_VALID_AGE_MIN=50
MODEL_VALID_AGE_MAX=104

# Auth / API
TOKEN_TTL_HOURS=12

# Worker polling
JOB_POLL_SECONDS=2

# Hard cap on any request body, including a zipped DICOM series (512 MB)
MAX_UPLOAD_BYTES=536870912
```

## 6. Coding conventions

- **Python**: `black` for formatting, `ruff` for linting, type hints on all function signatures in `backend/` and `ml/src/`. Notebooks are exempt from linting.
- **JavaScript**: `eslint` + `prettier`, functional React components with hooks, no class components.
- **Commits**: small, one logical change each. Prefix with the area, e.g. `ml: add group-aware split utility`, `backend: add /visits/{id}/analyze endpoint`.
- **Branching**: `main` is always deployable. Feature branches per task, short-lived, merged via PR even in a 2-person team, so the diff is reviewable.
- **No secrets committed.** `.env` is gitignored; `.env.example` documents the shape only.

## 7. Running the project locally

```bash
cp .env.example .env
docker-compose -f docker/docker-compose.yml up --build
```

This should bring up `db`, `api`, and `worker`. The frontend is run separately in development (`npm run dev` inside `frontend/`) until it is added to docker-compose as a fourth service.

**GPU note**: extraction is much faster on a GPU. If your development machine has none, run extraction for OASIS-2 on a university lab machine or a free cloud notebook, save the outputs under `ml/data/processed/extracted/`, and have the app read the cached results for demo patients. Manual volume entry keeps the app usable without any GPU.

## 8. Testing expectations

- **`ml/tests/` (87 passing) is the current suite**: `test_splitting.py` (group-aware splits, plus a test that deliberately constructs a leaky split and asserts the detector raises on it — keep that test), `test_validation.py` (clinical ranges, age flag-and-allow, scale-bug errors, flat-image and scan-format rules), `test_labeling.py` (stage labels and baseline-aware pair construction, including the ADNI2 regression), `test_progression.py` (reference shape, interval guard, speed labels), `test_extraction_schema.py` (extraction→model keys/units and the one-sided-hemisphere guard), `test_overlay.py` (slice selection, radiological L/R orientation, PNG generation, NIfTI end-to-end, missing inputs), `test_survival_stacked.py` (stage labels, out-of-fold stacking, Cox alpha selection, paired bootstrap), `test_stage_imbalance.py` (schema path follows `data_dir`, per-class metrics, subject-level paired delta), `test_stage_metrics_ci.py` (point metrics, subject-level bootstrap determinism, dropped resamples) and `test_train_survival.py` (old split roles preserved, unseen subjects drawn per event stratum, non-estimable horizon named and NaN, CV summary skips non-numeric columns).
- **Still missing from `ml/tests/`**: `test_features.py`.
- `ml/tests/conftest.py` puts `ml/src` on `sys.path` so test files can `from splitting import ...` without per-file path hacking. `pytest.ini` sets `pythonpath = src` and `testpaths = tests`. Run tests with the venv active: `cd ml && pytest tests/ -v`.
- **`backend/tests/` (70 passing)**: `test_scoring.py` (schema mismatch, volume scales, ICV rule, stage/risk output, progression, validation errors and age flag-and-allow, artifact unwrapping), `test_explain.py` (additive stage/risk attribution) and `test_api.py` (auth, patient CRUD, manual visit → queued job, flat-image rejection with the manual-entry offer, scan upload queuing extraction, worker success → `ready` with a prediction, extraction failure → `failed` with the offer, upload size cap, DICOM/zip conversion, lone `.hdr`/`.img` rejection, work-dir cleanup, review only after `ready`, and the ROI overlay endpoint: 404 without one, PNG with one, worker recording the path).
- The API tests run against a throwaway SQLite database with the `get_session` dependency overridden; `alembic upgrade head` is verified separately against SQLite. Postgres-specific behaviour (`FOR UPDATE SKIP LOCKED`) is exercised only in the worker code path, so run one real Postgres smoke test before deploying.
- Do not aim for high coverage everywhere; aim for tests on the parts that are easy to silently break (leakage, schema drift, extraction/model mismatch, wrong routing) and expensive to discover late.
