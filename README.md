# AlzTrack

Longitudinal, explainable AI assistant for MCI → Alzheimer's conversion risk: a clinician uploads a volumetric T1 MRI + cognitive scores and gets brain volumes, a current-stage classification, a 1/2/3-year conversion-risk estimate, progression since baseline, SHAP evidence, and a PDF report.

- **Backend**: FastAPI + PostgreSQL + a polling job worker (Python 3.11)
- **ML**: XGBoost stage classifier + CoxPH survival model + FastSurfer extraction (Python 3.11)
- **Frontend**: React + Vite

> MRI scan data is **not** in this repository (OASIS-2 scans are ~43 GB and ADNI requires a data-use agreement). The **tabular** ADNI/OASIS exports the pipeline reads are tracked under `ml/data/`; treat them as restricted research data. See §4 for how to bring scans in.

> **Artifact status (December 2026):** the saved pair/fusion tables and the fusion models were built before the ADNI2 pairing fix, so re-running notebooks 04 → 09 will change every pair/fusion number. The stage and survival artifacts are not affected by that change. See `AUDIT_AND_PLAN.md` (Audit-list review).

## 0. Fresh-machine checklist (lab PC, local extraction — no Colab)

A clone already contains the code, the trained models (`ml/models/`), the tabular ADNI/OASIS
exports under `ml/data/` and the measured result tables. Only three things are installed by hand:
**Python 3.11**, **Postgres**, and **FastSurfer + dcm2niix** (the binaries that turn a T1 scan
into volumes). Nothing in the app path needs Colab.

```bash
# 1. code + tabular data + models
git clone https://github.com/saifkilic/AlzTrack.git alztrack
cd alztrack

# 2. one Python 3.11 venv shared by backend/ and ml/
python3.11 -m venv .venv311        # Windows: py -3.11 -m venv .venv311
source .venv311/bin/activate       # Windows: .venv311\Scripts\activate
pip install -r backend/requirements.txt -r ml/requirements.txt -r ml/requirements_week1_additions.txt

# 3. config (values to edit: §2)
cp .env.example .env

# 4. database
docker compose -f docker-compose.yml up -d
cd backend && alembic upgrade head && cd ..

# 5. external binaries (§6): a FastSurfer checkout with run_fastsurfer.sh -> FASTSURFER_HOME,
#    and dcm2niix on PATH for DICOM uploads

# 6. prove extraction works from the CLI before wiring it into the app (§6.1)
cd ml/src && python extraction.py run <t1.nii.gz> sub-001 /tmp/fs_out cuda && cd ../..

# 7. run the three services (§5), then the tests (§8)
```

The worker reads `FASTSURFER_HOME`, `EXTRACTION_USE_GPU`, `EXTRACTION_TIMEOUT_SECONDS`,
`WORK_DIR` and `UPLOAD_DIR` at startup, so restart the worker after editing them.

**Windows / lab PC:** FastSurfer is Linux-only and the worker runs
`<FASTSURFER_HOME>/run_fastsurfer.sh` through `subprocess`, so **start the API and the worker
inside WSL2** (or on a Linux box), with `FASTSURFER_HOME` a Linux path. Cloning inside the WSL
filesystem (`~/alztrack`, not `/mnt/c/...`) avoids a large I/O penalty on extraction. The Vite
frontend can run on either side; it calls `http://127.0.0.1:8000` by default and reads
`VITE_API_BASE` (see `frontend/src/api.ts`) if the API lives elsewhere.

## 1. Prerequisites

| Tool | Version | Notes |
|---|---|---|
| Python | 3.11 | 3.14 has no `scikit-survival` wheel. One venv shared by `backend/` and `ml/`. |
| Node.js | 18+ (with npm) | For the Vite frontend. |
| Docker + docker-compose | any recent | Postgres 16 only (no Redis/Celery). |
| `dcm2niix` | any | On `PATH` for DICOM → NIfTI conversion. |
| FastSurfer | 2.7.0 | Linux/WSL2 checkout containing `run_fastsurfer.sh`. GPU recommended; seg-only mode here (no FreeSurfer licence needed). |
| (optional) FreeSurfer | 7.x | Only for the offline recon-all agreement check. Needs a licence. |

GPU is strongly recommended for extraction (~minutes/scan vs. hours on CPU). FreeSurfer `recon-all` is Linux-only; run it on a Linux GPU box or Colab.

## 2. Clone and configure

```bash
git clone <your-repo-url> alztrack
cd alztrack
cp .env.example .env
# Edit .env: set SECRET_KEY, FASTSURFER_HOME, EXTRACTION_* to match your machine.
```

Key `.env` values to set on a GPU PC (see `01_PROJECT_STRUCTURE.md` §5 for the full list):

- `DATABASE_URL` — default `postgresql+psycopg://alztrack:alztrack@localhost:5432/alztrack`
- `MODEL_DIR=ml/models` (relative to repo root)
- `FASTSURFER_HOME` — where FastSurfer is installed (e.g. `/opt/fastsurfer`)
- `EXTRACTION_USE_GPU=true`
- `EXTRACTION_TIMEOUT_SECONDS` — measure on your hardware; default 7200
- `FS_LICENSE` — only if your FastSurfer mode needs a FreeSurfer licence
- `ML_SRC_PATH` — optional; overrides the default `ml/src` that the backend imports scoring/extraction from

## 3. Python environment

```bash
python3.11 -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r backend/requirements.txt
pip install -r ml/requirements.txt -r ml/requirements_week1_additions.txt
```

`ml/requirements_week1_additions.txt` adds `scikit-survival` and a newer `nibabel`.

## 4. Database

Start Postgres:

```bash
docker-compose -f docker-compose.yml up -d
# or: docker compose -f docker/docker-compose.yml up -d  (if you use docker/)
```

Apply migrations:

```bash
cd backend
alembic upgrade head
cd ..
```

## 5. Run the services (three terminals)

Terminal 1 — API:

```bash
source .venv/bin/activate
cd backend
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Terminal 2 — worker (polls the jobs table; runs FastSurfer):

```bash
source .venv/bin/activate
cd backend
python -m app.worker.job_runner
```

Terminal 3 — frontend:

```bash
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173`. The API is at `http://127.0.0.1:8000`.

## 6. FastSurfer extraction (local, high-GPU PC)

No Colab needed. The worker calls `ml/src/extraction.py`, which wraps FastSurfer in seg-only mode.

1. Install FastSurfer (stable) per its docs, e.g. into `/opt/fastsurfer`, and set `FASTSURFER_HOME`.
2. Ensure `dcm2niix` is on `PATH` (`which dcm2niix`).
3. Upload a scan through the app (NIfTI/MGZ/Analyze/DICOM zip) — the worker extracts volumes + ROI overlay.

The in-app path is `backend/app/services/extraction.py` → `ml/src/extraction.py`:

1. `prepare_volume` converts the upload into one 3D NIfTI (`.nii`/`.nii.gz`/`.mgz` pass through a
   4D check; an Analyze `.hdr`/`.img` pair becomes NIfTI; DICOM is converted with `dcm2niix`).
2. `fastsurfer_command` builds `<FASTSURFER_HOME>/run_fastsurfer.sh --seg_only --device cuda|cpu`.
3. `scan_summary` reads the segmentation and stats: hippocampus, lateral ventricles and
   entorhinal (DKT) in mm³. **Both hemispheres must be present** — a one-sided label set is an
   error naming the missing labels, never half a structure.
4. `extract_volumes` returns those volumes, `mask_vol_mm3` (seg-only writes no ICV, so scoring
   estimates ICV from it with `ml/icv_proxy_v1.json`), the runtime, and the ROI overlay PNG.
   Overlay rendering is non-fatal: its failure is stored in `VisitFeatures.overlay_error`.

Nothing blocks the app while it runs: the visit stays `processing`, the job is polled by the
worker, and per-visit work dirs under `WORK_DIR` are deleted when the job ends.

### 6.1 Verify the extractor on the lab PC before touching the app

Run these from `ml/src` in the same environment the worker uses (activate the venv first):

```bash
# a) does FastSurfer resolve, and what command is built?
python extraction.py command /path/t1.nii.gz sub-001 /tmp/fs_out cuda

# b) run it on one scan (~7 min on a T4; expect much longer on CPU)
python extraction.py run /path/t1.nii.gz sub-001 /tmp/fs_out cuda

# c) volumes + head-size proxies from that output folder
python extraction.py summary /tmp/fs_out/sub-001

# d) are the volumes inside the ADNI training range?
python extraction.py audit /tmp/fs_out/sub-001/mri/aparc.DKTatlas+aseg.deep.withCC.mgz \
  /tmp/fs_out/sub-001/stats/aseg+DKT.VINN.withCC.stats ../data/interim/adni_clean.csv

# e) overlay PNG (what the app shows next to the volumes)
python extraction.py overlay /tmp/fs_out/sub-001/mri/orig.mgz \
  /tmp/fs_out/sub-001/mri/aparc.DKTatlas+aseg.deep.withCC.mgz /tmp/roi_overlay.png
```

If (a) prints a path under `FASTSURFER_HOME` and (c) prints three non-`None` volumes, the app's
upload → `done` path will work. If `run` fails with `FileNotFoundError` or exit 126/127, the
worker is not seeing `run_fastsurfer.sh` (wrong `FASTSURFER_HOME`, or running the worker on
Windows outside WSL — see §0).

### 6.2 Batch OASIS-2 runs (research, not the app path)

```bash
cd ml
source ../.venv311/bin/activate       # Windows: ../.venv311\Scripts\activate
python src/extraction.py prepare <raw_oasis_root> <out_dir> <MRI ID> [...]
python src/extraction.py batch <nifti_dir> <fs_out_root> reports/extraction_results.csv cuda
python src/extraction.py calibrate reports/extraction_results.csv data/interim/oasis2_clean.csv
python src/extraction.py overlay <t1.nii.gz> <segmentation.mgz> <out.png>
```

Or the helper script:

```bash
bash ml/scripts/colab_fastsurfer_overlay.sh <t1_dir> <out_root>
python ml/scripts/import_colab_outputs.py <zip>
```

Measure real runtime on your hardware and set `EXTRACTION_TIMEOUT_SECONDS` to ~3× that.

## 7. Scan data (tabular tables are in the repo, scans are not)

The **tabular** exports are tracked, so a fresh clone needs no data download to train, evaluate or
serve the models: `ml/data/raw/adni/` (reconstructed ADNIMERGE tables), `ml/data/interim/`
(`adni_clean.csv`, `oasis2_clean.csv`, pair tables), `ml/data/processed/` (feature tables, frozen
splits) and `ml/reports/` (metrics, extraction results). Only the **scans** are excluded by
`.gitignore`. To use them:

- Place OASIS-2 under `ml/data/raw/oasis2/` (demographics + one folder per session).
- Rebuild the ADNI merged table: `cd ml && python convert_adni.py`.
- FastSurfer outputs go under `ml/data/processed/extracted/` or `backend/data/uploads/`.

Never commit `.nii`/`.nii.gz`/`.mgz`/`.dcm` files or the subject folders. The tabular tables are
restricted research data (ADNI data-use agreement / OASIS registration): keep the repository private
and do not redistribute them.

## 8. Tests

```bash
# ML (87 passing)
cd ml && pytest tests/ -v

# Backend (70 passing) — needs a throwaway DB; tests use SQLite automatically
cd backend && pytest tests/ -v
```

## 9. Optional: reports

The simplified plain-English PDF is at `ml/reports/AlzTrack_Simplified_Results_Report.pdf` (source: `ml/reports/simplified_results_report.html`). Regenerate with headless Chrome:

```bash
"/c/Program Files/Google/Chrome/Application/chrome.exe" --headless=new --disable-gpu \
  --no-first-run --no-default-browser-check \
  --user-data-dir="${TMPDIR:-/tmp}/alztrack-pdf-profile" \
  --no-pdf-header-footer \
  --print-to-pdf="$PWD/ml/reports/AlzTrack_Simplified_Results_Report.pdf" \
  "file://$PWD/ml/reports/simplified_results_report.html"
```

## 10. Troubleshooting

- **Extraction fails / no GPU**: set `EXTRACTION_USE_GPU=false`, or run extraction on a GPU box and import outputs. Manual volume entry keeps the app usable without any GPU.
- **`dcm2niix` missing**: install it and ensure it's on `PATH`; otherwise DICOM uploads fail with an explicit message.
- **Postgres `FOR UPDATE SKIP LOCKED`**: only exercised against real Postgres; run one smoke test before deploying.
- **Model schema mismatch**: bump the model version suffix (`_v2`) and update `scoring.py`; never silently proceed.

See `01_PROJECT_STRUCTURE.md`, `02_DATA_PIPELINE_AND_MODEL_TRAINING.md` and `03_EXECUTION_PLAN.md` for the full architecture and pipeline.