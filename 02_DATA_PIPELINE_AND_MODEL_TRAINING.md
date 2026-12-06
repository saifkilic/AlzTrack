# AlzTrack — Data Pipeline and Model Training Guide

This document is the complete, ordered specification for the `ml/` pipeline: problem definition through evaluation. It is written to be handed to a coding agent working inside `ml/`. Follow the steps in order — later steps assume earlier ones are done correctly, especially the leakage-free splitting step, which nothing downstream is valid without.

---

## Revision note

Compared with the earlier version of this document:

1. **The 2D fallback classifier is removed** (old Section 8.4, its PyTorch dependencies, and its validation routing). It is documented as future work only.
2. **Section 11 is now a volume-extraction pipeline (FastSurfer)**, not just an overlay generator. The volumes it produces are what the model consumes for a newly uploaded scan, so it has a feature-availability audit and a train-serve agreement check attached.
3. **Section 9 (Evaluation) is expanded**: leakage demonstration, ablation ladder, calibration, confidence intervals, a diagnosis-based secondary label, and the extraction agreement check.
4. Section 2.2 now describes the ADNIMERGE2 reconstruction that actually happened.
5. **Two different questions, two different models.** `survival_adni_v1` (CoxPH, ridge) is the forward risk: "how soon is this patient likely to progress", 1/2/3-year horizons, baseline-style features, censoring. Fusion v2 (calibrated LightGBM, test ROC-AUC 82.5% at the shipped artifact) is now loaded as a separate **retrospective interval head**: given a baseline and a follow-up, did a CDR increase occur between them? Its response block says exactly that and points to the survival risk for what happens next, because the interval it classifies has already elapsed. The baseline visit reports no risk and no interval judgement at all. This revision also records the progression-percentile module, the ICV proxy and the measured extraction runtime.

---

## 0. Problem definition

**Task**: given a patient's brain MRI-derived measurements and cognitive scores, produce:

- **Every visit**: a cross-sectional **stage** — Normal / MCI / Alzheimer's-consistent — plus the **probability of a CDR increase within 1, 2 and 3 years**.
- **Second visit onward**: how much the patient has **progressed** since baseline (and since the previous visit): %-change per structure per year, a percentile against ADNI patients who did not progress, and the fastest-changing structure.

**Why separate models, not one**: the stage model needs only this visit's features. A risk model built on deltas would have nothing to use on a first visit, and zero-filling would emit a false "no change" signal, so risk is modelled with a time-to-event target on baseline-only features. Progression is a descriptive comparison against a reference distribution, not a trained model.

**Where the input volumes come from**: the prediction models consume regional brain volumes. In training, these are the FreeSurfer-derived columns already present in ADNIMERGE. In the app, a newly uploaded volumetric T1 scan is processed by an extraction step (FastSurfer seg-only, Section 11) that outputs volumes in the same units; the clinician can alternatively enter volumes manually. Seg-only extraction emits no ICV/eTIV, so ICV is estimated from FastSurfer's MaskVol with a calibrated line (Section 11.3) and flagged as estimated. There is no image model in this project. Flat or non-volumetric inputs are rejected (Section 12).

**Methodological foundation, not a novel claim**: the leakage-free, group-aware evaluation protocol used throughout this pipeline is adopted from Ghiasi et al. (2026), which established it on OASIS-2. This project's own contribution is applying it to ADNI as the primary dataset, and building the extraction step, fusion model and application around it — not the evaluation methodology itself.

---

## 1. Environment setup

```bash
cd ml
python3.11 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`ml/requirements.txt`:
```
pandas>=2.0
numpy>=1.24
scikit-learn>=1.4
lightgbm>=4.0
shap>=0.44
nibabel>=5.1
matplotlib>=3.8
seaborn>=0.13
joblib>=1.3
jupyter>=1.0
pytest>=8.0
python-dotenv>=1.0
pyreadr>=0.5      # only needed to rebuild ADNIMERGE_lite.csv from the .rda tables (Section 2.2)
```

**Scope note**: every prediction model here is tabular (LightGBM / scikit-learn). FastSurfer and FreeSurfer are **not** installed via pip: FastSurfer runs from its own container image (see Section 11) and FreeSurfer is used only offline as a reference. There is no `torch`/`torchvision` dependency in this project.

---

## 2. Dataset gathering

### 2.1 OASIS-2

- Demographics CSV and imaging sessions (Part 1, Part 2, ...) go under `ml/data/raw/oasis2/`.
- Each imaging session folder (`OAS2_XXXX_MRY/`) contains `.img`/`.hdr` (Analyze format) or `.nii` (NIfTI) files — both are standard, nothing is broken if you see either. Convert to NIfTI (nibabel can do this) before passing to the extraction step.
- Viewing a scan without writing code (sanity check only): install **ITK-SNAP** or **MRIcroGL**, open one `.img`/`.hdr` or `.nii` file, confirm it looks like a brain.
- Viewing/loading in code:
  ```python
  import nibabel as nib
  img = nib.load('data/raw/oasis2/OAS2_0001_MR1/mpr-1.nifti.hdr')
  data = img.get_fdata()
  print(data.shape)   # e.g. (256, 256, 128)
  ```

### 2.2 ADNI (ADNIMERGE2 → `ADNIMERGE_lite.csv`)

- Log in to `ida.loni.usc.edu`.
- Navigate: **PROJECTS → ADNI → Download → Study Data → Data & Database → Study Data**.
- ADNI now ships **ADNIMERGE2**, an R source package of ~200 `.rda` tables, not a single CSV. Convert the needed tables (REGISTRY, PTDEMOG, MMSE, CDR, DXSUM, the four `UCSFFSX*` tables, DATADIC) with `pyreadr`, look up volumetric field codes in DATADIC, and build `ml/data/raw/adni/ADNIMERGE_lite.csv` keyed on RID + VISCODE. (This was done during Phase 1b; WholeBrain was found unusable at 50/28,858 rows and dropped.)
- Note that the four `UCSFFSX*` tables correspond to different FreeSurfer versions. Keep the source table/version as a column so it can be used in the robustness check (Section 9.5).
- Raw ADNI scan downloads are **not needed** for the core pipeline — the tables already contain pre-computed FreeSurfer volumes. Only revisit if the extraction agreement check (Section 9.5) needs ADNI raw scans as a stretch.

### 2.3 Directory rule

`ml/data/raw/` is write-once. Never edit or overwrite files here after download. All cleaning output goes to `ml/data/interim/`, all model-ready output goes to `ml/data/processed/`. This makes every step reproducible from raw data forward.

---

## 3. First look / exploratory data analysis

Do this in `ml/notebooks/`, not in `ml/src/` — notebooks are for exploration, `src/` is for logic that gets reused.

Checklist for both datasets:
- [ ] `.head()`, `.info()`, `.describe()` on the tabular data.
- [ ] Number of unique subjects vs. number of rows (confirms multiple visits per subject).
- [ ] Distribution of visits-per-subject (subjects with only 1 visit cannot form a baseline→follow-up pair — count how many that affects).
- [ ] Missingness per column (`df.isnull().sum()`), especially MMSE and CDR.
- [ ] Class balance: how many rising-CDR (converting) visit-pairs vs. stable ones, once labels exist (Section 5). **Record the absolute number of converting pairs and converting subjects per dataset** — on OASIS-2 this is likely small, which limits how much any comparison can be trusted (see Section 9.4).
- [ ] Age distribution — record the actual min/max, this becomes `MODEL_VALID_AGE_MIN`/`MAX` in the backend `.env`, not a guessed number.
- [ ] Load 3–5 raw scans with `nibabel`, plot a middle slice with `matplotlib`, confirm they look like brains (basic data integrity check before trusting the dataset at all).

---

## 4. Data cleaning

- Drop or flag rows with missing subject ID, visit code, or CDR (CDR is required to construct labels).
- Check for duplicate subject/visit combinations; if found, keep the first occurrence and log how many were dropped.
- Standardize column names and types across ADNI and OASIS-2 separately — **do not merge the two datasets into one table at any point**, they stay logically separate throughout (see proposal Section 2 / Section 5.1).
- Save cleaned tables to `ml/data/interim/adni_clean.csv` and `ml/data/interim/oasis2_clean.csv`.

---

## 5. Label construction

The target is not a per-row label — it is a statement about change between two visits, built per subject.

```python
def make_pairs(df, id_col, visit_col, cdr_col):
    pairs = []
    for sid, g in df.sort_values(visit_col).groupby(id_col):
        base = g.iloc[0]
        for _, follow in g.iloc[1:].iterrows():
            label = int(follow[cdr_col] > base[cdr_col])  # 1 = Converted
            pairs.append((sid, base, follow, label))
    return pairs
```

- Rising CDR between baseline and follow-up → `Converted` (1). Flat/non-rising → `Stable` (0).
- **Immediately drop CDR from the input feature set** after the label is derived — this is the exact leakage Ghiasi et al. identified (CDR predicting CDR). MMSE stays in, it is an independent measure. Also drop CDGLOBAL/CDR-SB style columns, and the `followup_DIAGNOSIS` / `followup_DX*` columns (already caught and closed in Phase 2).
- Subjects with only one visit produce no pairs and are excluded from the conversion-risk training set — but they are still usable for the separate cross-sectional (first-visit) model (Section 8.3).
- **Time horizon**: record and report the time gap between baseline and follow-up for every pair, and write the exact label definition in one place (`labeling.py` docstring and the report). A panelist will ask exactly what "Converted" means.

### 5.1 Secondary label (robustness analysis only)

The primary label is a CDR increase. Most of the literature defines conversion from a change in *diagnosis* (CN → MCI → AD). Build a second, diagnosis-based label on ADNI (for example, MCI at baseline → AD at follow-up) and report the fusion model's performance on it as a **secondary analysis**. The DX columns are used only to build this label and are excluded from inputs, exactly as in the primary pipeline. This makes results comparable to more of the literature and shows the conclusions do not depend on one label choice.

---

## 6. Feature engineering

Implement in `ml/src/features.py`.

- **Head-size normalization**: divide volumetric features (Hippocampus, Ventricles, Entorhinal) by ICV/eTIV, or use OASIS-2's provided ASF. Raw volume is dominated by skull size, not disease. (WholeBrain was dropped: too sparse in ADNI.)
- **Longitudinal deltas** (conversion-risk model only): Δvolume and ΔMMSE between baseline and follow-up.
- **Demographic covariates**: age, sex, education.
- **Shipped risk model (`survival_adni_v1`), 7 features**: `Hippocampus_norm`, `Ventricles_norm`, `Entorhinal_norm` (volume / ICV × 1000), `MMSE`, `AGE`, `sex`, `EDUC` — all from the baseline visit, no deltas. This is deliberately different from the fusion vector: at the first visit there is no follow-up to difference against.
- **Shipped stage model (`cross_sectional_adni_v3`), 7 features**: `Hippocampus_norm`, `Ventricles_norm`, `Entorhinal_norm` on the `volume / ICV` scale, `MMSCORE`, `AGE`, `PTGENDER_encoded`, `PTEDUCAT`.
- **Fusion v2 vector (served as the interval head), 16 features**: baseline volumes/MMSE, deltas, interval, rates and demographics. At its shipped `f1_tuned` threshold of **0.2664** on the 888 held-out test pairs (184 positive, 20.7%), the artifact scores **precision 52.1%, sensitivity 59.8%, specificity 85.7%**, accuracy 80.3%, F1 55.7% and ROC-AUC 82.5% (TP 110, FP 101, TN 603, FN 74). Reproduced by `ml/scripts/evaluate_fusion_operating_point.py` into `ml/reports/fusion_adni_operating_point.csv`, and `fusion_adni_test_metrics.csv` is regenerated from the same artifact so the two agree.

  Threshold trade-off, all measured on the same artifact and test pairs: at **0.5** precision 70.5% / sensitivity 42.9% / specificity 95.3%; at **0.2664** 52.1 / 59.8 / 85.7; at the sensitivity-targeted **0.1223** 32.7 / 87.5 / 52.8. The pre-regeneration table recorded 49.4 / 65.8 / 82.4 at 0.5 and AUC 81.9 — those came from the notebook's in-memory model, not the saved artifact, so the shipped artifact's numbers replace them; the drop in sensitivity at 0.5 is large enough that the threshold choice must be justified explicitly, not defaulted. At 0.2664 about half of flagged intervals are false alarms, which is why every response reports the threshold and its source.
- **Only features the extraction step can produce at inference belong in these vectors.** Section 11 defines a feature-availability audit; if it removes a feature (for example entorhinal), update `FeatureConfig`, retrain, and bump the artifact version. This is cheap to do now and expensive to discover after the app is built.
- Pin the exact column order and names used here — this is the schema `backend/app/services/scoring.py` must match exactly at inference time (see Project Structure doc, Section 4).

---

## 7. Leakage-free splitting

This is the single most important step in the entire pipeline — every downstream result is invalid if this is wrong.

```python
from sklearn.model_selection import StratifiedGroupKFold

sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
for train_idx, test_idx in sgkf.split(X, y, groups=subject_ids):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
```

- Group by `RID` (ADNI) or `Subject ID` (OASIS-2) — **never** a plain random row-level split.
- Use nested cross-validation: an outer group-aware loop for the unbiased performance estimate, an inner group-aware loop for hyperparameter search. Forgetting to group the inner loop too is a subtler repeat of the same bug.
- Put every preprocessing step (imputation, scaling, any oversampling) inside a `Pipeline` so it is fit only on the training fold.
- Write a unit test that asserts no subject ID appears in both a train and test fold — this is cheap to write and catches the single most damaging possible bug in this project.

---

## 8. Model training

### 8.1 Baseline reproduction (OASIS-2) — notebook 08 / `freeze_models.py`

Reproduce Ghiasi et al. (2026) as closely as the different task formulation allows before building anything else: SVC and LightGBM, same feature exclusions (CDR out), same group-aware split.

- Target for sanity-check, not a goal to beat: SVC ≈ 73.3% precision / 89.1% ROC-AUC; LightGBM ≈ 69.7% accuracy. **Verify these figures against the paper before quoting them.** The proposal states this comparison is protocol-level, not like-for-like.
- If results are far off, check the splitting logic and CDR-exclusion logic first — that is where this kind of bug almost always is.

### 8.2 Fusion model (ADNI) — evaluated, then superseded (notebook 09)

- Built as specified: group-aware split, CDR excluded, logistic-regression baseline then LightGBM/XGBoost, probability calibration, F1 and sensitivity-targeted thresholds, SHAP, fairness and missingness robustness checks.
- Test-set results of the **shipped artifact** at its `f1_tuned` threshold (0.2664): accuracy 80.3%, precision 52.1%, sensitivity 59.8%, specificity 85.7%, F1 55.7%, ROC-AUC **82.5%**; at 0.5: 84.5 / 70.5 / 42.9 / 95.3, and at 0.1223: 60.0 / 32.7 / 87.5 / 52.8. Calibrated and blend variants were also evaluated. Numbers reproduced by `ml/scripts/evaluate_fusion_operating_point.py`, which also regenerates `fusion_adni_test_metrics.csv`.
- **Why it is not the forward risk**: its label is "a CDR increase happened between these two visits", which requires the follow-up visit to already exist. The clinical question the app asks next is what happens *after* the current visit. A model trained on realised change cannot answer that without leaking the outcome, and at a first visit there is nothing to difference against. It is therefore served as an explicitly labelled interval judgement (with that caveat in the payload), not as a forecast; the survival model remains the forward risk. Threshold: the artifact's `f1_tuned` value (0.2664), recorded in every response with its source.

### 8.2b Survival model (ADNI) — `train_survival.py` (SHIPPED)

- **One row per subject**, features from the baseline visit only, target = time to first CDGLOBAL increase; right-censored at the last visit with a CDGLOBAL.
- Baseline visit is the first visit with every feature present; subjects already at CDGLOBAL ≥ 3 are dropped (cannot increase further); visits less than 30 days after baseline do not count as follow-up.
- Models compared under nested CV: **CoxPH (ridge)**, Random Survival Forest, GradientBoostingSurvival. Selection is on CV C-index, with the simpler CoxPH preferred when it is within 0.005 of the best.
- Metrics: Harrell C-index, time-dependent AUC at 1/2/3 y, Brier skill vs a Kaplan–Meier null, subject bootstrap CI. Test set is guarded by `survival_test_scored.flag` and scored once.
- **Shipped result**: CoxPH (ridge), CV C-index 0.738 ± 0.028; test C-index **0.781** (95% CI 0.748–0.817), AUC 0.848 / 0.820 / 0.868 and Brier skill 0.117 / 0.183 / 0.366 at 1/2/3 y (`ml/reports/survival_test_results.csv`). RF and GBSA were within noise on CV (C-index 0.739–0.740).
- The subject split reuses the old frozen partition, so a subject that was in `adni_test.csv` stays in test — one row per subject makes the split group-aware by construction.
- The artifact shipped is the **dev-fit** model, so the reported test numbers describe exactly the artifact in `ml/models/`.

### 8.3 Cross-sectional model (stage) — `cross_sectional_adni_v3` (SHIPPED)

- Trained on single-visit rows (not pairs) with the CDR-derived 3-class target (`labeling.cdr_to_stage`: 0 → Normal, 0.5 → MCI, ≥1 → Alzheimer's-consistent). Features: normalized volumes + MMSE + demographics (no deltas).
- Same group-aware-split discipline applies even though there are no pairs. Held-out subject split lives in `adni_cross_sectional_test.csv` / `_train_val.csv`.
- **v3 = XGBoost**, chosen over LightGBM on group-aware CV (macro AUC-OVR **0.833 vs 0.832** — a 0.1 pp difference, i.e. within noise and not backed by a paired test; notebook 10 selects on CV rank alone), with a custom MCI class weight of 1.5x. Test: accuracy **67.61%**, macro-F1 **0.670**, macro-AUC-OVR **0.849** (`cross_sectional_test_metrics.csv`), with subject-level bootstrap 95% CIs from `stage_metrics_ci.py` (`cross_sectional_test_metrics_ci.csv`): **0.6458–0.7054**, **0.6373–0.6992**, **0.8280–0.8678**.
- A decision-threshold override ("if p(MCI) ≥ t, call it MCI") was built and evaluated in notebook 10; it is **shipped disabled** (`use_mci_threshold: false`, plain argmax), but the rule and its tests remain in case the threshold is re-enabled after the clinician conversation.
- v1 and v2 artifacts are kept for comparison; the backend loads v3.

### 8.4 Deferred: 2D image classifier

A slice-based 2D CNN fallback for flat images was considered and descoped. It would reintroduce slice-level leakage risk (Yagis et al. 2021) and adds a second modeling stack for a weak clinical benefit. It is documented as future work only. Flat images are rejected (Section 12); manual volume entry covers the case where no volumetric scan is available.

### 8.5 Class imbalance handling

Applies to the fusion model (8.2) and cross-sectional model (8.3).

In order of preference:
1. `class_weight='balanced'` — simplest, no synthetic data.
2. Threshold tuning on the validation fold rather than the default 0.5 cutoff.
3. SMOTE, only if needed, and only applied inside the training fold after splitting (inside the `Pipeline`) — applying it before splitting is itself a leakage bug.

---

## 9. Evaluation

Model selection and all decisions below use cross-validation and validation folds only. **The frozen held-out test set is scored exactly once, at the very end, after every modelling decision (features, threshold, calibration) is frozen.**

### 9.1 Headline metrics

- Accuracy, Precision, Sensitivity (Recall), Specificity, F1-Score, ROC-AUC — plus PR-AUC, balanced accuracy and MCC, because of class imbalance.
- For the survival model the headline is the C-index plus time-dependent AUC and Brier skill at 1/2/3 y; accuracy-style metrics do not apply to a censored target.
- Report Sensitivity/Specificity for the Converted class explicitly — this is the clinically relevant number, and the one the field struggles with, not overall accuracy.
- Report **95% confidence intervals** (bootstrap resampling *by subject*, not by row). With few converters, intervals will be wide — say so, and do not claim one model beats another unless the intervals support it.
- OASIS-2 baseline result is compared against Ghiasi et al.'s published figures as a protocol-level reference. The ADNI fusion model has no direct published equivalent and is evaluated on its own merits.

### 9.2 Leakage demonstration (`src/leakage_demo.py`, notebook 12)

Same model, same data, two splits: a plain random row-level split versus the group-aware split. Report both scores side by side, on both datasets. This shows directly why earlier papers were inflated. Also run:
- **CDR ablation** on OASIS-2: with vs. without CDR as an input. The with-CDR score should be implausibly high.
- **Shuffled-label test**: shuffle labels and train. AUC should fall to about 0.5; if it does not, there is leakage.

### 9.3 Ablation ladder (`src/ablation_ladder.py`, notebook 13)

Add features step by step and report each rung with confidence intervals:
1. MMSE only
2. + demographics (age, sex, education)
3. + normalized volumes
4. + delta features

This is the honest answer to "does the MRI actually help?". Expect MMSE and age to carry much of the signal; report the size of the volumes' increment whatever it turns out to be.

### 9.4 Calibration and small-sample honesty

- Because the app displays a probability, check calibration: reliability curve, Brier score, and Platt or isotonic calibration if needed (fit inside the training folds).
- Count converters. If a dataset has only a few dozen, say so next to every metric.
- Check robustness across ADNI FreeSurfer versions/phases (the `UCSFFSX*` source column) — evaluate per version, or report performance per version.
- Secondary label (Section 5.1): report the diagnosis-based results in a separate table.

### 9.5 Extraction agreement check (no notebook yet — this is the outstanding item)

The models train on FreeSurfer-derived volumes but are scored, in the app, on FastSurfer-derived volumes. Measure how much that matters:
- On a small subset of OASIS-2 scans (start with 10–15 subjects), run FastSurfer (the mode you will deploy) and full FreeSurfer `recon-all` (leave it running in the background; it takes hours per scan). Compare hippocampus, ventricles and ICV: correlation, mean bias, and Bland–Altman plots.
- OASIS-2 does not ship FreeSurfer volumes; it ships eTIV, nWBV and ASF from its own pipeline. Use eTIV as a cheap second check on the ICV estimate.
- **Noise sensitivity**: perturb the volume inputs of a trained model by the observed FastSurfer-vs-FreeSurfer bias and spread, and measure how much the predicted risk moves.
- Report the result honestly as a limitation. Do not claim the two tools are interchangeable unless the data show it.

Save all metrics tables, calibration curves, ablation tables, confusion matrices and agreement plots to `ml/reports/`.

### 9.6 Progression reference (`ml/src/progression.py`)

The app's progression block is a comparison, not a model: each structure's worsening %/year is interpolated into the 0–100 percentile curve of ADNI pairs that did **not** progress (`progression_reference_v1.json`, built from the training pairs only, ≥ 0.5 y intervals). "Faster than most stable patients" is ≥ 75th percentile, "much faster" ≥ 95th. The reference file records its own limits: ADNI pairs normalise each visit by that visit's ICV while the app reuses the baseline ICV (so app percentiles are slightly conservative), segmentation noise between two scans is not measured, and "stable" includes many MCI patients. Pairs from one subject are not independent, so the percentiles are descriptive.

### 9.7 ICV and per-structure sensitivity (`ml/src/icv_sensitivity.py`)

Because the app supplies ICV from a proxy, the final models were re-scored on held-out rows after deliberately corrupting ICV (random 3% / 5% / 9.4%, systematic ±5% / ±10%) and each structure (±10% / ±20%). Nothing is retrained. Results: at 9.4% random ICV error, 92.5% of stage predictions are unchanged and macro-AUC moves by −0.007; per-structure offsets are worse than ICV error (hippocampus −20% costs 8.8 accuracy points). Saved to `icv_sensitivity_*.csv` and `structure_offsets_*.csv`.

---

## 10. Explainability

```python
import shap
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_visit)
```

- Computed on the trained fusion model. This is not a separate research add-on — its output is what populates the AI Risk Assessment screen's "factors behind this score" breakdown in the product.
- Volumes are correlated (hippocampus, ventricles, ICV), so SHAP splits credit among them. Say that SHAP describes model behavior, not causation.

---

## 11. Volume extraction and overlay branch (parallel pipeline)

- **Input**: a volumetric T1-weighted MRI (OASIS-2 for development and demo; any uploaded scan at inference).
- **Tool**: FastSurfer, run in a container. Prefer its segmentation-only mode if the final feature set allows it; the full surface pipeline is slower. FreeSurfer is used offline as the reference (Section 9.5), not in the app.
- **Output**: (a) a region-of-interest overlay image for the MRI Analysis Workspace, and (b) volumetric numbers in the exact schema ADNIMERGE uses, so they can go straight into the models. Both come from the **same scan**, so the evidence the clinician sees and the numbers the model uses agree.
- This step does not feed the models for ADNI/OASIS-2 *training* data (which already have volume columns); it matters for a live uploaded scan at inference time and for the OASIS-2 end-to-end demo.

### 11.1 Feature-availability audit (do this first)

Before finalizing `FeatureConfig`, check which model features the extraction step can actually produce, with the same definition and units as the training column:

| Model feature | ADNI training source | Check at inference |
|---|---|---|
| Hippocampus | UCSF FreeSurfer hippocampal volumes (`ST29SV` / `ST88SV`) | Sum of left and right hippocampus labels from the segmentation output |
| Ventricles | Ventricular volumes (`ST37SV` / `ST96SV`) | Confirm against DATADIC which ventricle definition ADNI used, then match it from the segmentation labels |
| Entorhinal | Cortical volumes (`ST24CV` / `ST83CV`) | Cortical parcellation; may need the surface-based pipeline or a different label definition, so verify whether segmentation-only mode provides it and whether it matches the ADNI definition |
| ICV | `ST10CV` | Verify that an ICV estimate is produced in the mode you will run |

**Decision rule**: any feature that cannot be produced at inference with a matching definition inside the runtime budget is dropped from `FeatureConfig`, and the models are retrained on the reduced set (bump to `_v2`). Do not keep a feature in the model that the app cannot supply.

### 11.2 Practical details

- **DICOM**: a real clinical export is DICOM (one file per slice). The worker now converts it itself: upload a `.zip` of the series (or a single `.dcm`), `dcm2niix` runs during the extraction job, and the resulting volume is checked to be 3D before FastSurfer. `dcm2niix` must be installed on the worker's PATH; if it is missing the visit fails with an explicit message rather than a generic conversion error.
- **One scan per OASIS-2 session**: OASIS-2 has 3–4 raw acquisitions per visit meant to be averaged; pick one representative scan (e.g. `mpr-1`) per session instead of processing all of them.
- **Runtime (measured)**: FastSurfer 2.7.0 `--seg_only` on a Colab T4 took a median **400.7 s** (max 455.9 s) over 13 OASIS-2 first-visit scans, all 13 successful (`ml/reports/extraction_results.csv`). That measurement is what `EXTRACTION_TIMEOUT_SECONDS=7200` is built on (roughly 3x the worst case, with headroom for a slower CPU-only box).
- **What seg-only does not give you**: no ICV/eTIV (`ICV_true` is empty for every scan), and Entorhinal is a DKT-label voxel count rather than a surface-based volume. Both are handled in 11.3 rather than hidden.
- **Asynchronous by design**: extraction runs in the worker, never in the API request. The visit shows `processing` until it is `ready` for review.
- **Work directories are ephemeral**: each visit gets `WORK_DIR/visit_<id>` for the unzipped archive, dcm2niix output and FastSurfer tree. It is deleted when the job finishes — success or failure — because the volumes are already in the database. A kernel-killed worker can leave one behind, so the worker prunes directories older than `WORK_DIR_MAX_AGE_HOURS` (48 h) at startup.
- **Failure handling**: if extraction fails or its output is implausible, the visit is marked `failed` and the clinician is offered manual volume entry. Nothing is scored on a failed extraction. This is implemented in `backend/app/worker/tasks.py` and covered by `backend/tests/test_api.py`.
- **ROI overlay**: rendered by `ml/src/overlay.py` from the same segmentation the volumes came from, inside the extraction job — details in 11.4.

### 11.3 ICV proxy (added after the audit)

Seg-only FastSurfer writes `MaskVol` but no ICV. `ml/icv_proxy_v1.json` fits `ICV = -172952.9 + 1.21161 × MaskVol` on the 13 extracted scans against OASIS-2 eTIV: Pearson r **0.984**, leave-one-out mean absolute error **3.12%** (worst 9.42%), raw proxy bias −7.75%. Outside the fitted MaskVol range [1,103,492; 1,797,828] mm³ the line is an extrapolation and the app flags it. The proxy is calibrated to OASIS eTIV and the ADNI models used FreeSurfer ICV — assumed comparable, **not verified**. A 13-scan sanity check scoring the real app chain against recorded CDR agreed on 8/13 stages with the proxy and 7/13 with true ICV; mean absolute 2-year risk difference between the two ICV sources was 0.005 (`ml/reports/oasis_scan_check.csv`). Treat the proxy as a documented limitation, not a substitute for measured ICV.

### 11.4 ROI overlay

`ml/src/overlay.py` produces the evidence image the MRI workspace shows, from the same segmentation the volumes were read from: a 2×3 panel of coronal, axial and sagittal slices chosen at the hippocampus and lateral ventricles, with semi-transparent structure masks, boundary contours, R/L, A/P and I/S orientation markers, a colour legend, and the measured volumes in the header. T1 and segmentation are canonicalised to RAS before slicing; a length-1 4D axis is squeezed; if the shapes disagree it falls back to FastSurfer's `orig.mgz`, otherwise it resamples the labels with nearest-neighbour.

- **Where it runs**: in the worker, inside the extraction job, after the volumes are read. The PNG is written to `UPLOAD_DIR/visit_<id>/roi_overlay.png` — deliberately outside `WORK_DIR`, so the per-visit cleanup (11.2) does not delete it — and recorded in `VisitFeatures.overlay_path`.
- **How it is served**: `GET /visits/{id}/overlay` returns the PNG (`image/png`), or 404 with an explanation when there is none. Manually entered visits never have an overlay.
- **CLI**: `python extraction.py overlay <t1.nii.gz|orig.mgz> <segmentation.mgz> <out.png>`.
- **Failure is non-fatal but recorded**: a rendering exception (or a missing segmentation file) is caught so the visit still scores; `overlay_path` stays NULL and the reason is stored in `VisitFeatures.overlay_error`, returned with the visit and appended to the `GET /visits/{id}/overlay` 404 detail.
- **Coverage**: 5 unit tests (`ml/tests/test_overlay.py`: slice selection, empty segmentation, PNG generation, NIfTI end-to-end, missing inputs) and 5 backend tests (404 without an overlay, 404 for a missing visit, PNG served, worker records the path, a recorded failure surfaced in the 404 detail).

---

## 12. Input validation (garbage-input and out-of-range protection)

Implement in `ml/src/validation.py`, reused by `backend/app/services/validation.py`.

- **File format check, before anything else runs**: require a real DICOM series (zipped) or NIfTI/MGZ/Analyze volume. Reject flat 2D images (JPEG/PNG) outright with a clear message and an offer of manual volume entry — this alone blocks the "uploaded a photo of a car" failure mode, since a JPEG cannot pass as a valid volumetric scan. There is no fallback model. The accepted set is one registry (`validation.SCAN_FORMATS`); the worker dispatches from the same one, and tests assert the two cannot drift apart. Zipped archives are extracted with path-traversal and size guards, and a genuine 4D (multi-volume) series is refused instead of being handed to FastSurfer. Uploads are capped by `MAX_UPLOAD_BYTES` (default 512 MB, zips included): refused from Content-Length before parsing, then enforced again on the bytes written. A standalone Analyze half — `.img` **or** `.hdr` — is rejected at upload, since neither is usable alone; send both in a `.zip` or use `.nii.gz`.
- **Age-range check**: compare the patient's age against the actual training data's min/max age (computed in Section 3, not guessed). If out of range, still allow the clinician to run the analysis, but flag the result clearly: *"Outside the age range this model was validated on — interpret with additional caution."*
- **Extraction sanity check**: if extraction fails outright or produces an anatomically implausible result (for example no plausible brain mask, or volumes far outside the range seen in the training data), mark the visit `failed` rather than producing a confident but meaningless prediction, and offer manual volume entry.
- **Volume range check**: compare each extracted or manually entered volume against the training distribution (for example, beyond the observed min/max or an extreme percentile). Flag rather than silently score. Implemented as `check_feature_ranges` against each artifact's `training_ranges`, where a value beyond 5× max or below 0.2× min is treated as an error (a unit/scale bug), not a warning.
- **ICV rule**: ICV is required at scoring time. It can be measured/typed in, or estimated from MaskVol via the proxy (flagged `icv_estimated`, with a separate `icv_extrapolated` warning outside the fitted range). A visit with neither is rejected, not scored — because every volume feature is divided by ICV.
- **Confidence flagging (backstop, not primary defense)**: if class probabilities are low or unusually flat, mark the result `inconclusive, recommend re-upload or manual review`. Do not rely on this alone — a confidently-wrong prediction on garbage input is exactly the failure mode this whole section exists to prevent, and softmax-style confidence alone does not reliably catch it.
- **Volume provenance flag**: record whether volumes were extracted or manually entered (`volume_source`) and show it wherever the result is shown.
- Optional stretch: a small binary "is this a brain MRI" gatekeeper run before extraction.

---

## 13. Model export

```python
import joblib
joblib.dump(model, 'models/cross_sectional_adni_v3.joblib')   # or survival_adni_v1, baseline_oasis2_v1
```

- Version the filename (`_v1`, `_v2`, ...) every time the feature schema or training data changes.
- Store the exact feature column order/names alongside the artifact (e.g. a small `.json` sidecar file) so `backend/app/services/scoring.py` can validate against it at load time. For the survival model the sidecar also records `volume_scaling` (`volume / ICV * 1000`), which differs from the stage model's `volume / ICV`; `scoring.py` reads the scale from the sidecar instead of assuming one.
- Also store the training-set min/max/percentiles per feature in the sidecar, so the volume range check (Section 12) has something to compare against.
- If calibration is used, export the calibrated model, not the raw one.
- **Current artifacts**: `cross_sectional_adni_v3.joblib` (+ `_schema.json`, includes the decision rule flags), `survival_adni_v1.joblib` (+ `_schema.json`), `progression_reference_v1.json`, `icv_proxy_v1.json`. `freeze_models.py ranges|smoke` adds/refreshes `training_ranges` and load-tests every artifact.

---

## 14. Definition of done for this phase

Status as of 2026-11-12. Ticked items are built and verified; the unticked ones are the real remainder.

- [x] Both datasets cleaned and saved to `ml/data/interim/`.
- [x] Label construction (primary CDR label and secondary DX label) implemented. Unit tests for `labeling.py`/`features.py` are still missing.
- [x] Leakage-free split implemented and unit-tested (no subject crosses train/test, plus a test that the detector fires on a deliberately leaky split).
- [x] OASIS-2 baseline reproduced (protocol-level; `baseline_oasis2_v1`, CV ROC-AUC 0.702, ~37 converting pairs — report the nested-CV figure, not the best-of-grid one).
- [x] Fusion model trained, calibrated and evaluated with the full metric set and CIs; held-out test used once. Superseded by 8.2b and not shipped.
- [x] Survival risk model trained, selected on CV, evaluated once on the frozen test set, and exported (`survival_adni_v1`).
- [x] Cross-sectional stage model trained separately and exported (`cross_sectional_adni_v3`).
- [x] Leakage demonstration, shuffled-label test and CDR ablation completed and saved to `ml/reports/` (`leakage_demo.csv`: ADNI random 0.839 vs group 0.789; shuffled 0.514; OASIS-2 with-CDR 0.634 vs no-CDR 0.640 — CDR adds nothing once the split is grouped).
- [x] Ablation ladder and calibration completed (`ablation_ladder.csv`: MMSE 0.616 → +demographics 0.620 → +volumes 0.658 → +deltas/rates 0.807 for LogReg).
- [x] SHAP explainability working, on both the fusion model and the shipped stage model.
- [x] Feature-availability audit done: hippocampus/ventricles/entorhinal are produced; **ICV is not** (seg-only), handled by the proxy in 11.3.
- [x] Extraction producing volumes on 13 OASIS-2 scans; measured runtime recorded (median ~400 s/scan).
- [x] ROI overlay implemented (`ml/src/overlay.py`), generated in the worker, stored outside the ephemeral work dir and served by `GET /visits/{id}/overlay`; 5 unit + 4 backend tests.
- [ ] FastSurfer-vs-FreeSurfer agreement check (`recon-all` reference, Bland–Altman). Replaced for now by ICV proxy calibration + noise sensitivity (9.7); the tool-to-tool agreement result is still missing.
- [x] Input validation module written and unit-tested (rejects non-volumetric files, flags out-of-range age and volumes, marks failed extraction and offers manual entry); reused by the backend.
- [x] Model artifacts exported with versioned filenames and schema sidecars (baseline, fusion v2, survival v1, cross-sectional v3).
- [x] Extra beyond the original plan: progression reference (9.6), ICV/per-structure sensitivity (9.7), and an end-to-end OASIS sanity check through the real backend scoring path.
- [x] Zipped DICOM upload with worker-side `dcm2niix` conversion, one shared format registry for validation and extraction, and manual entry that accepts `mask_vol_mm3` alone (ICV proxy) instead of a measured ICV.
