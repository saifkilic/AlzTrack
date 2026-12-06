"""
ml/src/stage_imbalance.py

Does resampling help the rare AD class in the 3-class stage model?

The shipped stage model handles imbalance with custom class weights ({Normal 1.0, MCI 1.5, AD 1.5});
`class_weight="balanced"` was rejected earlier because it is frequency-inverse and MCI is the majority.
SMOTE+Tomek was only ever tested on the binary OASIS-2 baseline, never on this 3-class problem.

Arms compared here, on the SAME subject-grouped folds and the same fixed LightGBM:
  1. none
  2. custom_mci_1.5x                (shipped)
  3. smote_tomek                    (SMOTETomek inside an imblearn Pipeline, fold-train only)
  4. smote_tomek + custom weights   (resample, then weight the resampled training fold)

Reported: macro-F1, macro one-vs-rest AUC, per-class recall (Normal / MCI / AD), AD precision, accuracy,
and a subject-level paired bootstrap of delta macro-F1 (arm 4 - arm 2) with a 95% CI.

Discipline: resampling runs INSIDE the pipeline, so it is fitted on the training part of each fold only;
the held-out fold is never resampled. Rows are visits, so the bootstrap resamples SUBJECTS, not rows.

Paths: the feature schema is resolved next to data_dir (data_dir/../models), not from a fixed
"../models", so the script follows whichever cohort root you pass to run().

Run from ml/src:  python stage_imbalance.py
Outputs:          ../reports/stage_imbalance.csv, stage_imbalance_summary.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from splitting import assert_no_subject_leakage, get_group_kfold_splits  # noqa: E402

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.combine import SMOTETomek
    from imblearn.pipeline import Pipeline as ImbPipeline
    HAS_IMB = True
except ImportError:  # pragma: no cover
    HAS_IMB = False

ID_COL, LABEL_COL = "RID", "stage_encoded"
CLASS_NAMES = {0: "Normal", 1: "MCI", 2: "AD"}
CUSTOM_WEIGHTS = {0: 1.0, 1: 1.5, 2: 1.5}
N_SPLITS = 5
N_BOOT = 1000
SEED = 42


def make_clf(class_weight=None):
    return LGBMClassifier(
        objective="multiclass", num_class=3, n_estimators=300, learning_rate=0.05,
        num_leaves=31, min_child_samples=20, subsample=0.9, colsample_bytree=0.9,
        class_weight=class_weight, random_state=SEED, deterministic=True, force_row_wise=True, verbose=-1,
    )


def make_arm(name: str):
    """Return a fresh (unfitted) estimator for one imbalance arm."""
    if name == "none":
        return make_clf(None)
    if name == "custom_mci_1.5x":
        return make_clf(CUSTOM_WEIGHTS)
    sampler = SMOTETomek(smote=SMOTE(k_neighbors=3, random_state=SEED), random_state=SEED)
    if name == "smote_tomek":
        return ImbPipeline([("resample", sampler), ("clf", make_clf(None))])
    if name == "smote_tomek+custom":
        return ImbPipeline([("resample", sampler), ("clf", make_clf(CUSTOM_WEIGHTS))])
    raise ValueError(name)


ARMS = ("none", "custom_mci_1.5x", "smote_tomek", "smote_tomek+custom")
STAGE_MODEL = "cross_sectional_adni_v3"


def models_dir(data_dir: str) -> str:
    """The models folder sits beside the data folder (ml/models, ml/data), so data_dir locates it."""
    return os.path.join(os.path.dirname(os.path.normpath(data_dir)), "models")


def schema_path(data_dir: str, model_name: str = STAGE_MODEL) -> str:
    return os.path.join(models_dir(data_dir), f"{model_name}_schema.json")


def metrics(y_true, proba) -> dict:
    pred = proba.argmax(axis=1)
    rec = recall_score(y_true, pred, labels=[0, 1, 2], average=None, zero_division=0)
    prec = precision_score(y_true, pred, labels=[2], average=None, zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "macro_f1": f1_score(y_true, pred, average="macro", zero_division=0),
        "macro_auc_ovr": roc_auc_score(y_true, proba, multi_class="ovr", average="macro"),
        "recall_normal": rec[0], "recall_mci": rec[1], "recall_ad": rec[2],
        "precision_ad": float(prec[0]),
        "pred_ad_rate": float((pred == 2).mean()),
    }


def oof_proba(df, feature_cols, name, folds) -> np.ndarray:
    proba = np.full((len(df), 3), np.nan)
    for tr, va in folds:
        m = make_arm(name)
        m.fit(df.iloc[tr][feature_cols], df.iloc[tr][LABEL_COL].values)
        proba[va] = m.predict_proba(df.iloc[va][feature_cols])
    if np.isnan(proba).any():
        raise RuntimeError("some rows never landed in a validation fold")
    return proba


def paired_delta_macro_f1(df, proba_a, proba_b, n=N_BOOT, seed=0) -> dict:
    """Subject-level paired bootstrap: macro-F1(arm B) - macro-F1(arm A)."""
    y = df[LABEL_COL].values
    rng = np.random.default_rng(seed)
    subj = df.groupby(ID_COL).indices  # {subject: row positions}
    groups = list(subj.values())
    observed = (f1_score(y, proba_b.argmax(1), average="macro", zero_division=0)
                - f1_score(y, proba_a.argmax(1), average="macro", zero_division=0))
    deltas = []
    for _ in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[p] for p in pick])
        if len(np.unique(y[idx])) < 3:
            continue
        deltas.append(f1_score(y[idx], proba_b[idx].argmax(1), average="macro", zero_division=0)
                      - f1_score(y[idx], proba_a[idx].argmax(1), average="macro", zero_division=0))
    deltas = np.asarray(deltas)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p = float(min(1.0, 2 * min((deltas <= 0).mean(), (deltas >= 0).mean())))
    return {"delta_macro_f1": float(observed), "ci_low": float(lo), "ci_high": float(hi),
            "p_two_sided": p, "n_boot": int(len(deltas))}


def run(data_dir="../data", report_dir="../reports") -> dict:
    if not HAS_IMB:
        sys.exit("imbalanced-learn is not installed. pip install 'imbalanced-learn>=0.12'.")
    path = os.path.join(data_dir, "processed", "adni_cross_sectional_train_val.csv")
    if not os.path.exists(path):
        sys.exit(f"{path} not found; run notebook 10 first.")
    schema = schema_path(data_dir)
    if not os.path.exists(schema):
        sys.exit(f"{schema} not found; pass a data_dir whose parent folder also holds models/.")
    df = pd.read_csv(path)
    feature_cols = json.load(open(schema))["feature_cols"]
    df = df.dropna(subset=feature_cols + [LABEL_COL, ID_COL]).reset_index(drop=True)
    print(f"{len(df)} visits, {df[ID_COL].nunique()} subjects | class share: "
          f"{(df[LABEL_COL].value_counts(normalize=True).sort_index() * 100).round(1).to_dict()}")

    folds = get_group_kfold_splits(df, ID_COL, LABEL_COL, n_splits=N_SPLITS, random_state=SEED)
    for tr, va in folds:                      # no visit from one subject on both sides of a fold
        assert_no_subject_leakage(df, ID_COL, tr, va)

    t0, rows, probas = time.time(), [], {}
    for arm in ARMS:
        proba = oof_proba(df, feature_cols, arm, folds)
        probas[arm] = proba
        r = metrics(df[LABEL_COL].values, proba)
        r["arm"] = arm
        rows.append(r)
        print(f"  {arm:20s} macro-F1 {r['macro_f1']*100:.1f} | AD recall {r['recall_ad']*100:.1f} "
              f"| MCI recall {r['recall_mci']*100:.1f} | Normal recall {r['recall_normal']*100:.1f} "
              f"| AD precision {r['precision_ad']*100:.1f}")
    res = pd.DataFrame(rows)[["arm", "accuracy", "macro_f1", "macro_auc_ovr", "recall_normal",
                              "recall_mci", "recall_ad", "precision_ad", "pred_ad_rate"]]

    delta = paired_delta_macro_f1(df, probas["custom_mci_1.5x"], probas["smote_tomek+custom"], seed=SEED)
    delta_ad = paired_delta_macro_f1(df, probas["custom_mci_1.5x"], probas["smote_tomek"], seed=SEED)
    summary = {
        "cohort": "ADNI cross-sectional train/val visits, subject-grouped 5-fold",
        "n_visits": int(len(df)), "n_subjects": int(df[ID_COL].nunique()),
        "class_share": {CLASS_NAMES[int(k)]: float(v) for k, v in df[LABEL_COL].value_counts(normalize=True).items()},
        "resampling": "SMOTETomek(SMOTE(k_neighbors=3)) inside an imblearn Pipeline, fold-train only",
        "paired_delta_macro_f1_smote_plus_weights_vs_weights": delta,
        "paired_delta_macro_f1_smote_vs_weights": delta_ad,
        "rule": "resampling is worth shipping only if delta macro-F1 is positive with a 95% CI excluding 0",
        "runtime_seconds": round(time.time() - t0, 1),
    }
    os.makedirs(report_dir, exist_ok=True)
    res.round(4).to_csv(os.path.join(report_dir, "stage_imbalance.csv"), index=False)
    json.dump(summary, open(os.path.join(report_dir, "stage_imbalance_summary.json"), "w"), indent=2)

    print("\n" + res.round(3).to_string(index=False))
    for label, d in (("SMOTE+Tomek+weights vs weights", delta), ("SMOTE+Tomek vs weights", delta_ad)):
        print(f"\n{label}: delta macro-F1 {d['delta_macro_f1']:+.3f} "
              f"(95% CI {d['ci_low']:+.3f} .. {d['ci_high']:+.3f}, p={d['p_two_sided']:.3f})")
    print(f"\nWrote {report_dir}/stage_imbalance.csv, stage_imbalance_summary.json")
    return summary


if __name__ == "__main__":
    run()
