# AlzTrack

Longitudinal, explainable AI assistant for MCI → Alzheimer's conversion risk: a clinician uploads a volumetric T1 MRI + cognitive scores and gets brain volumes, a current-stage classification, a 1/2/3-year conversion-risk estimate, progression since baseline, SHAP evidence, and a PDF report.

- **Backend**: FastAPI + PostgreSQL + a polling job worker (Python 3.11)
- **ML**: XGBoost stage classifier + CoxPH survival model + FastSurfer extraction (Python 3.11)
- **Frontend**: React + Vite

> Scan data is **not** in this repository (OASIS-2 is ~43 GB and ADNI requires a data-use agreement). Code, trained models, reports and small tabular data are. See §4 for how to bring scans in.

## 1. Prerequisites

| Tool | Version | Notes |
|---|---|---|
| Python | 3.11 | 3.14 has no `scikit-survival` wheel. One venv shared by `backend/` and `ml/`. |
| Node.js | 18+ (with npm) | For the Vite frontend. |
| Docker + docker-compose | any recent | Postgres 16 only (no Redis/Celery). |
| `dcm2niix` | any | On `PATH` for DICOM → NIfTI conversion. |
| FastSurfer | 2.7.0 | GPU recommended; runs in seg-only mode here (no FreeSurfer licence needed). |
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
4. For batch OASIS-2 runs (research), use the ML CLI:

```bash
cd ml
source ../.venv/bin/activate
python src/extraction.py prepare <raw_oasis_root> <out_dir> <MRI_ID> [...]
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

## 7. Scan data (not in repo)

OASIS-2 and ADNI scans are excluded by `.gitignore`. To use them:

- Place OASIS-2 under `ml/data/raw/oasis2/` (demographics + one folder per session).
- Rebuild the ADNI merged table: `cd ml && python convert_adni.py`.
- FastSurfer outputs go under `ml/data/processed/extracted/` or `backend/data/uploads/`.

Never commit `.nii`/`.nii.gz`/`.mgz`/`.dcm` files or the subject folders.

## 8. Tests

```bash
# ML (43 passing)
cd ml && pytest tests/ -v

# Backend (57 passing) — needs a throwaway DB; tests use SQLite automatically
cd backend && pytest tests/ -v
```

## 9. Optional: reports

The simplified plain-English PDF is at `ml/reports/AlzTrack_Simplified_Results_Report.pdf` (source: `ml/reports/simplified_results_report.html`). Regenerate with headless Chrome:

```bash
"/c/Program Files/Google/Chrome/Application/chrome.exe" --headless=new --disable-gpu \
  --no-first-run --no-default-browser-check \
  --user-data-dir="C:/Users/abc/AppData/Local/Temp/alztrack-pdf-profile" \
  --no-pdf-header-footer \
  --print-to-pdf="D:/FYP/alztrack/ml/reports/AlzTrack_Simplified_Results_Report.pdf" \
  "file:///D:/FYP/alztrack/ml/reports/simplified_results_report.html"
```

## 10. Troubleshooting

- **Extraction fails / no GPU**: set `EXTRACTION_USE_GPU=false`, or run extraction on a GPU box and import outputs. Manual volume entry keeps the app usable without any GPU.
- **`dcm2niix` missing**: install it and ensure it's on `PATH`; otherwise DICOM uploads fail with an explicit message.
- **Postgres `FOR UPDATE SKIP LOCKED`**: only exercised against real Postgres; run one smoke test before deploying.
- **Model schema mismatch**: bump the model version suffix (`_v2`) and update `scoring.py`; never silently proceed.

See `01_PROJECT_STRUCTURE.md`, `02_DATA_PIPELINE_AND_MODEL_TRAINING.md` and `03_EXECUTION_PLAN.md` for the full architecture and pipeline.