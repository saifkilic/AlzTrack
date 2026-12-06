# AlzTrack — ML pipeline

Offline research pipeline for AlzTrack: data preparation, feature engineering, leakage-free
splitting, model training/evaluation and the scan → volumes extraction branch.

**What the app loads** (see `../01_PROJECT_STRUCTURE.md` §4):

| Artifact | Role |
|---|---|
| `models/cross_sectional_adni_v3.joblib` + `_schema.json` | Stage (Normal / MCI / Alzheimer's-consistent) from one visit |
| `models/survival_adni_v1.joblib` + `_schema.json` | Risk of a CDR increase within 1/2/3 years (CoxPH) |
| `models/progression_reference_v1.json` | Percentiles of worsening %/year in ADNI patients who did not progress |
| `icv_proxy_v1.json` | ICV from FastSurfer `MaskVol` (seg-only extraction emits no ICV) |

Research-only artifacts (not loaded by the app): `baseline_oasis2_v1` (Ghiasi et al.
protocol-level baseline), `fusion_adni_v2` (binary pair model, superseded by the survival
model), `cross_sectional_adni_v2` / `cross_sectional_v1` and `fusion_adni_v1`.

> **Artifact status (December 2026).** `data/interim/adni_pairs.csv`,
> `data/processed/adni_features.csv`, `adni_train_val.csv` / `adni_test.csv`,
> `models/fusion_adni_v1.joblib` / `fusion_adni_v2.joblib` and
> `models/progression_reference_v1.json` were built from the **pre-fix**
> 10,007-pair / 2,257-subject table. Notebook 04 now builds ~6,765 pairs / 2,004 subjects,
> so re-running 04 → 05 → 07 → 09 changes every pair and fusion number. The cross-sectional
> stage tables and the survival table are built from `adni_clean.csv` and are **not**
> affected by the pairing change. The rebuild is tracked in `../AUDIT_AND_PLAN.md`.

---

## 1. Environment

Python **3.11** (3.14 has no `scikit-survival` wheel).

```bash
cd ml
python3.11 -m venv .venv311
source .venv311/bin/activate          # Windows: .venv311\Scripts\activate
pip install -r requirements.txt -r requirements_week1_additions.txt
```

`requirements_week1_additions.txt` adds `scikit-survival` (the survival model) and a newer
`nibabel` (FastSurfer `.mgz`, OASIS-2 Analyze files).

## 2. Data layout

```
data/raw/            # write-once, never edited
  adni/ADNIMERGE_lite.csv + the reconstructed .rda tables as CSV
  oasis2/            # demographics + one folder per session (43 GB)
data/interim/        # adni_clean.csv, oasis2_clean.csv, *_pairs.csv
data/processed/      # feature tables, frozen splits, calib_niftis/
reports/             # metrics tables, figures, extraction results
models/              # serialized artifacts + schema sidecars
```

MRI scans are git-ignored (OASIS-2 alone is 43 GB). The **tabular** exports under `data/raw/` and the derived CSVs in `data/interim/` and `data/processed/` **are** tracked; treat them as restricted research data (ADNI data-use agreement / OASIS registration) and do not redistribute them.

## 3. ADNI merge table

ADNI now ships `ADNIMERGE2` as an R package of ~200 `.rda` tables, so the merged table is
rebuilt once:

```bash
python convert_adni.py        # .rda → CSV (pyreadr), keyed on RID + VISCODE
```

Volumetric field codes came from `DATADIC`: hippocampus `ST29SV`/`ST88SV`, ventricles
`ST37SV`/`ST96SV`, entorhinal `ST24CV`/`ST83CV`, ICV `ST10CV`. `WholeBrain` was dropped
(present in 50/28,858 rows).

## 4. Pipeline order

Notebooks are exploration; reusable logic lives in `src/`. The numbered order that produced
the current tables:

```bash
jupyter lab            # notebooks/01 … 07: EDA, labeling, features, splitting
```

Then, in this order:

```bash
cd src

# 1. survival risk model (ships) — writes reports/survival_*.csv + models/survival_adni_v1*
python train_survival.py cvonly     # CV only, never touches the test set
python train_survival.py            # scores the frozen test set ONCE (flag-file guarded)
python train_survival_stacked.py    # E8: stage-conditioned Cox, nested CV, paired bootstrap (dev only)
python stage_imbalance.py           # SMOTE/Tomek vs class weights for the rare AD class (5-fold, grouped)

# 2. stage model: notebooks/10_cross_sectional_model.ipynb (v3 = XGBoost)
# 3. baseline reproduction: notebooks/08_baseline_oasis2.ipynb

# 4. freeze artifacts: add training_ranges to schemas, retrain OASIS-2 baseline, smoke-load all
python freeze_models.py env | oasis | ranges | smoke | all

# 5. evaluation depth
python leakage_demo.py              # random vs group split, CDR ablation, shuffled labels
python ablation_ladder.py           # MMSE → demographics → volumes → deltas, bootstrap CIs
python icv_sensitivity.py survival structures
python icv_sensitivity.py cross structures

# 6. progression reference (training pairs only, ≥ 0.5 y intervals)
python progression.py build

# 7. extraction branch
python extraction.py prepare  <raw_oasis_root> <out_dir> <MRI ID> [...]
python extraction.py batch    <nifti_dir> <fs_out_root> ../reports/extraction_results.csv cuda
python extraction.py calibrate ../reports/extraction_results.csv ../data/interim/oasis2_clean.csv
python extraction.py overlay   <t1.nii.gz|orig.mgz> <segmentation.mgz> <out.png>
```

`overlay.py` (used by the `overlay` command and by the backend worker) renders the 6-panel
coronal/axial/sagittal ROI figure from a T1 volume plus its segmentation — masks, contours,
orientation markers, legend and the measured volumes — and returns the PNG path.

`python scripts/make_results_gallery.py` builds `reports/results_gallery.html`, a self-contained
visual summary (overlay panel, a real OASIS-2 T1 slice, and the model report figures). The overlay
panel uses real FastSurfer output when `data/processed/fastsurfer/*/roi_overlay.png` exists, and
a clearly-labelled synthetic phantom only as a fallback.

### Real anatomy and the recon-all agreement check (Colab, not Windows)

FastSurfer ships Linux containers and `recon-all` is Linux-only; both want at least 8 GB of RAM,
so neither runs on this laptop. The two runners are ready:

1. `bash scripts/colab_fastsurfer_overlay.sh <t1_dir> <out_root>` — installs FastSurfer (stable),
runs `--seg_only` on every `.nii(.gz)` in `<t1_dir>` and renders `roi_overlay.png` per subject.
No FreeSurfer licence is needed for segmentation. Use `ml/data/processed/calib_niftis` as input.
2. Download `/content/fastsurfer_outputs.zip`, then
`python scripts/import_colab_outputs.py <zip>` and rebuild the gallery: the overlay panel becomes
real anatomy.
3. `bash scripts/colab_recon_all.sh <t1_dir> <recon_out>` — the FreeSurfer reference. Needs a
licence (`FS_LICENSE`) and roughly 3–8 h per subject on Colab's 2 vCPUs; a many-core CPU VM is the
sane place to run it.
4. `python src/agreement.py --fastsurfer <root> --recon <recon_out> --out ../reports/agreement.csv`
— bias, 95% limits of agreement, mean absolute % error and a Bland–Altman plot per structure.

`freeze_models.py` refuses to use a file with `test` in its name for `training_ranges`, and
prints which table it used per model — check that line.

## 5. Measured facts (not published figures)

- **Extraction runtime**: FastSurfer 2.7.0 `--seg_only` on a Colab T4, 13 OASIS-2 first-visit
  scans, all successful: median **400.7 s**, max 455.9 s (`reports/extraction_results.csv`).
- **ICV proxy**: r 0.984 vs OASIS eTIV, leave-one-out mean absolute error 3.12% (worst 9.42%),
  fitted MaskVol range 1,103,492–1,797,828 mm³. Outside that range it extrapolates and the app
  flags it.
- **Survival model**: CV C-index 0.738 ± 0.028; test C-index 0.781 (95% CI 0.748–0.817);
  time-dependent AUC 0.848 / 0.820 / 0.868 at 1/2/3 y.
- **Stage model**: test accuracy 67.61% (95% CI 64.58–70.54), macro-F1 0.670 (63.73–69.92),
  macro-AUC-OVR 0.849 (82.80–86.78); CIs are subject-level bootstrap, `src/stage_metrics_ci.py` →
  `reports/cross_sectional_test_metrics_ci.csv`.
- **Fusion v2 operating point** (served as the retrospective interval head): threshold **0.2664**
  (`f1_tuned` from its schema), 888 held-out pairs / 184 positives → precision **52.1%**,
  sensitivity **59.8%**, specificity **85.7%**, accuracy 80.3%, F1 55.7%, ROC-AUC 82.5%
  (TP 110, FP 101, TN 603, FN 74). `scripts/evaluate_fusion_operating_point.py` reproduces it into
  `reports/fusion_adni_operating_point.csv` and regenerates `reports/fusion_adni_test_metrics.csv`
  from the same artifact; at 0.5 the artifact gives 70.5/42.9/95.3 and at 0.1223 it gives 32.7/87.5/52.8
  (precision/sensitivity/specificity). The previous table's 65.8% sensitivity at 0.5 came from the
  notebook model and is superseded.
- **Baseline (OASIS-2)**: CV ROC-AUC 0.702 with 37 converting pairs — protocol-level reference
  (the selected eTIV/ASF configuration gives 70.8, 95% CI 59.8–79.9; 2 of 21 paired comparisons
  exclude zero, which is about what chance alone predicts, so no feature set is demonstrably better).

## 6. Tests

```bash
cd ml && pytest tests/ -v      # 87 passing
```

- `test_splitting.py` — group-aware splits, including a deliberately leaky split that the
  detector must raise on.
- `test_validation.py` — clinical ranges, age flag-and-allow, scale-bug errors, flat-image rejection.
- `test_labeling.py` — stage labels and baseline-aware pair construction (ADNI2 regression).
- `test_progression.py` — reference shape/monotonicity, interval guard, speed labels.
- `test_extraction_schema.py` — extraction→model keys/units and one-sided-hemisphere guard.
- `test_overlay.py` — slice selection, radiological L/R, PNG generation, NIfTI end-to-end, missing inputs.
- `test_stage_metrics_ci.py` — point metrics, subject-level bootstrap determinism, dropped resamples.
- `test_train_survival.py` — old split roles preserved, unseen subjects drawn per event stratum, a
  non-estimable horizon is named instead of blanking the others, CV summary skips string columns.

`pytest.ini` sets `pythonpath = src`, so tests import modules directly (`from splitting import …`).

## 7. Known gaps

- **No standalone overlay regeneration.** A rendering failure is non-fatal and its reason is
  stored in `VisitFeatures.overlay_error` (and shown in the endpoint's 404 detail), but the only
  way to retry is a full re-analysis, because the segmentation lives in the cleaned work dir.
- **No FastSurfer-vs-FreeSurfer `recon-all` agreement run.** Its place is taken by ICV proxy
  calibration plus the sensitivity sweeps; the Bland–Altman result is still missing.
- **DICOM needs `dcm2niix` on the worker's PATH.** A zipped series (or a single `.dcm`) is converted during the extraction job; without the binary the visit fails with an explicit message. `dcm2niix` itself is not installed by this repository.
- `test_features.py` is not written.
- `src/config.py`, `data_loading.py`, `evaluate.py`, `explain.py`, `train_baseline.py`,
  `train_fusion.py` and `segmentation.py` are empty stubs — that logic currently lives in the
  notebooks and in the training/freeze scripts.
- Entorhinal from FastSurfer is a DKT-label voxel count, not a FreeSurfer surface volume; the
  resulting offset is measured in `reports/structure_offsets_*.csv`, not corrected.
