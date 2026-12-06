# AlzTrack — Code Reading Plan (notebook-led)

**Why this exists.** Most of AlzTrack's actual work happens in `ml/notebooks/`, not in `ml/src/`. The
modules hold the reusable logic; the notebooks hold the decisions, the sanity checks and the artifacts.
A reading plan that only walks `ml/src/` therefore misses where the pipeline is actually shaped. This
plan walks the **pipeline in order**, and for each step reads *notebook cells first, the module second*,
so every function you read has a concrete caller you have already seen.

**How to use it.** Six sessions of 75–90 minutes. Each session lists the exact cells, the module they
call, three questions you must answer from memory, one task, and the trap that makes that step worth
reading. Do not read `ml/src/` bottom-up; the order below is the order the data actually flows.

**Read-only rule.** Notebooks 02, 04, 05, 06, 07 **write** `data/interim` and `data/processed`. The
committed artifacts were produced before the pairing fix, so re-running 04/05/07 now changes every
fusion number in the report. Read the saved outputs; do not press "Run All" on those five unless you
have decided to rebuild the artifacts (see `AUDIT_AND_PLAN.md` §2.1). Cells that only load, count or
plot are safe.

---

## Map: notebook → code → artifact

| Notebook | Module it drives | Writes |
|---|---|---|
| 01_eda_oasis2, 02_eda_adni | none (inline pandas) | `interim/*_clean.csv` |
| 03_labeling_oasis2 | inline `make_pairs` (OASIS-2 only) | `interim/oasis2_pairs.csv` |
| 04_labeling_adni | `labeling.build_pairs` | `interim/adni_pairs.csv` |
| 05_features_adni, 06_features_oasis2 | `features.build_features`, `check_missingness_by_group` | `processed/*_features.csv` |
| 07_splitting | `splitting.get_holdout_split`, `get_group_kfold_splits`, `check_kfold_leakage` | `adni_train_val/test.csv`, `oasis2_cv.csv` |
| 08_baseline_oasis2 | inline pipelines (`imblearn` Pipeline) | `reports/baseline_oasis2_*`, `models/baseline_oasis2_v1` |
| 09_fusion_model | inline LightGBM/XGBoost + `explain` | `reports/fusion_adni_*`, `models/fusion_adni_v2` |
| 10_cross_sectional_model | `labeling.build_stage_labels` + `features` | `reports/cross_sectional_*`, `models/cross_sectional_adni_v3` |
| 11_adas_faq_cdrsb | none (coverage audit) | nothing (blocked by the export) |
| 12, 13, 14, 15 | `leakage_demo`, `ablation_ladder`, `extraction`, `train_survival` | `reports/leakage_demo*`, `ablation_ladder*`, `extraction_results.csv`, `survival_*` |
| 16_freeze_models_colab | `freeze_models.py` | model schemas + OASIS baseline |

Read `AUDIT_AND_PLAN.md` §1.4 (what reading these notebooks changed) before Session 1; it is the list of
things that look fine in code and are wrong in the data.

---

## Session 1 — What the cohorts actually are (90 min)

**Read, in this order**

1. `02_eda_adni.ipynb` — markdown m03–m15 and cells **c04** (load), **c06** (column diagnostics),
   **c10** (subjects vs rows), **c12** (missingness), **c16** (cleaning).
2. `ml/src/features.py` — the `ADNI_CONFIG` block only (`FeatureConfig` definition and its ADNI instance).
3. `01_eda_oasis2.ipynb` — cells **c06**, **c08**, **c10** (subjects, missingness, cleaning).
4. `02_DATA_PIPELINE_AND_MODEL_TRAINING.md` §2 (data provenance) — skim for the merge keys.

**Answer from memory**

1. Which column is the visit date, and why is `VISCODE` not trusted for ordering?
2. Which rows did cleaning drop, and on which keys was deduplicated?
3. How many OASIS-2 subjects survive cleaning, and which single subject is lost?

**Task.** Write the two cohort lines you would put in the paper: ADNI (subjects, visits, what was
dropped and why) and OASIS-2 (149 of 150, two missing MMSE rows).

**Trap.** `02` deduplicates on `RID` + `VISCODE`, not on date, so 192 same-day duplicates survive.
The pair builder pairs strictly later dates, so they are not used as follow-ups — but the cohort-flow
table must say "visits, not dates, were deduplicated" instead of implying the table is date-clean.

---

## Session 2 — Labels and pairs: the ADNI2 bug (90 min)

**Read, in this order**

1. `04_labeling_adni.ipynb` — **c03** (real visit order), **c05** (`build_pairs` call), **c07**
   (max-pairs sanity), **c11** (follow-up CDR columns), **c14** (`prev_cols` — the leakage drop list).
2. `ml/src/labeling.py` — `ADNI_BASELINE_REQUIRED` and `build_pairs`, top to bottom.
3. `ml/tests/test_labeling.py` — the ADNI2 regression test.
4. `03_labeling_oasis2.ipynb` — **c03** and **c05**, to see the OASIS-2 pair rule that this one replaced.

**Answer from memory**

1. What is a "baseline" under the corrected rule, and what does a pair's `label` mean?
2. Why does every ADNI2 subject fail the old rule, and at which exact step?
3. Which columns are dropped before saving, and which single one would leak the answer?

**Task.** Trace one ADNI2 subject by hand through `build_pairs` → `filter_complete_cases` and state
where it dies under the old rule and survives under the new one.

**Trap.** The new rule is in code but the saved `adni_pairs.csv` / `adni_features.csv` are still the
old ones. Any number you read from a report in this session is pre-fix; say so if you quote it.

---

## Session 3 — Features, splits, and the leakage control (90 min)

**Read, in this order**

1. `ml/src/features.py` — `build_features`, `filter_complete_cases`, the delta/rate helpers.
2. `05_features_adni.ipynb` — **c03** (the one call), **c05** (bias check), **c07** (the protocol
   cross-check that replaced "it's about age").
3. `07_splitting.ipynb` — **c03–c04** (frozen holdout → `adni_train_val`/`adni_test`), **c06** (k-fold
   on train/val only), **c10** (OASIS-2 per-fold assignment).
4. `ml/src/splitting.py` — `get_holdout_split`, `get_group_kfold_splits`, `assert_no_subject_leakage`.

**Answer from memory**

1. Which features exist only because there is a follow-up visit, and what happens to them at inference?
2. What exactly is grouped in the split, and what would leak if rows were shuffled?
3. Why is OASIS-2 evaluated by 5-fold CV instead of the 46-pair holdout the old plan quoted?

**Task.** Write the one-sentence answer to "why does volumetric missingness correlate with age?" —
it is protocol, not age (74.4 pp spread by `ORIGPROT`).

**Trap.** `ADNI_CONFIG` produces deltas and rates; the stage model must not see them. Check which
features the stage artifact's schema actually lists (7, no deltas) before assuming a feature set.

---

## Session 4 — The three models, rung by rung (2 × 75 min)

**Part A — the retrospective pair model (notebook 09)**

Read `09_fusion_model.ipynb` **c05** (search space), **c09** (OOF predictions), **c11** (isotonic
calibration), **c13** (sensitivity-targeted threshold), **c19** (`baseline_only_cols` — the 66.1%
reference), **c23** (export). Then `ml/src/ablation_ladder.py` — `ladder_table` (the four rungs) and
`subject_bootstrap`.

**Part B — the prospective survival model (notebook 15)**

Read `15_survival_model.ipynb` cells **c02** (the call, including `fast=True`) and **c03**, then
`ml/src/train_survival.py`: `build_survival_table`, `assign_split`, `model_zoo`, `evaluate`.

**Answer from memory**

1. How much of the fusion model's 82.46% AUC comes from follow-up information, and where is that
   number printed?
2. How are event and time defined for survival, and why is CDR never a feature?
3. Which horizons are estimable in each fold, and what did the old `evaluate` do when one was not?

**Task.** State the temporal-information ladder in one sentence with its three rungs and the measured
gap between them (see `AUDIT_AND_PLAN.md`, "The model-level claim to make").

**Trap.** `evaluate()` now loops per horizon and records `horizons_estimable`; a horizon it cannot
support is NaN *and named*. If you quote "AUC 0.848/0.820/0.868", say which folds those came from.

---

## Session 5 — The stage model and the imbalance decision (90 min)

**Read, in this order**

1. `10_cross_sectional_model.ipynb` — **c05** (CDR → stage), **c07** (features), **c12** (class-weight
   comparison), **c18** (OOF probabilities), **c20** (the chosen model), **c24** (export).
2. `ml/src/stage_imbalance.py` — `ARMS`, `oof_proba` and `paired_delta_macro_f1`.
3. `ml/reports/stage_imbalance.csv` + `stage_imbalance_summary.json` (the measured result).
4. `ml/src/stage_metrics_ci.py` — the bootstrap that gives the shipped test metrics their intervals.

**Answer from memory**

1. Why does `class_weight="balanced"` *hurt* MCI recall here?
2. What did SMOTE+Tomek actually buy, and what did it cost?
3. What are the 95% CIs on 67.61% accuracy and 0.849 macro-AUC?

**Task.** Write the two-sentence imbalance paragraph: weights shipped, resampling rejected, and the
one measured trade-off that justified it.

**Trap.** The stage model was selected on a 0.1 pp CV margin (XGBoost 83.3 vs LightGBM 83.2, no paired
test). Describe it as a tie broken by rank, not as evidence XGBoost is better.

---

## Session 6 — Extraction, overlay, and the seam to the app (90 min)

**Read, in this order**

1. `14_extraction_audit.ipynb` (3 cells) then `ml/src/extraction.py`: `fastsurfer_command`,
   `volumes_from_seg`, `scan_summary`, `estimate_icv`.
2. `ml/src/overlay.py`: `_orient_slice`, `VIEW_FLIP_H`, `render_overlay_grid`.
3. `backend/app/services/scoring.py`: `ScoringService.analyze` and `_build`.
4. `backend/app/services/extraction.py`: the worker path and the missing-structure message.
5. `12_leakage_demo.ipynb` and `13_ablation_calibration.ipynb` (3 cells each) — the two figures the
   paper leans on.

**Answer from memory**

1. Which DKT label pair makes hippocampus, and what happens if only one is present?
2. On a coronal slice, which side of the image is the patient's right, and where does the code put "R"?
3. What is the exact feature vector `scoring.py` builds, and in which order?

**Task.** Draw the inference path on one page: scan → FastSurfer → volumes → ICV (proxy) → stage →
risk → overlay, marking where the app can fail loudly.

**Trap.** FastSurfer entorhinal is a DKT voxel count, FreeSurfer's is a surface volume. Do not present
the three structures as equally comparable in the agreement chapter.

---

## If you fall behind

- **Protect Sessions 2, 3 and 4.** They hold the pairing fix, the leakage control and the ladder —
  the three things a panel will actually interrogate.
- Session 1 can shrink to the two cohort lines. Session 6 can shrink to `volumes_from_seg` and
  `_orient_slice`; the backend path is documented in `01_PROJECT_STRUCTURE.md` §4.
- Notebook 11 is a dead end until `ADAS13`/`FAQ`/`CDRSB` are re-exported; read only its markdown to
  know why the "richer MCI features" follow-up is blocked.

## After the read

You should be able to answer, without opening a file: what each model predicts, on which cohort and
split, which information it was allowed to see, and what its paired comparison against the rung below
it showed. If any of those five is missing for a model, that is the gap to close before writing.
