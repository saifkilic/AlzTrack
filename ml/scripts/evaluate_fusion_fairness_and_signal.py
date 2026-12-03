"""Fairness by recorded sex, and the baseline-only signal check, for the shipped fusion_adni_v2.

Both tables previously recorded numbers from the pre-final notebook model. This script recomputes
them from the artifact in ml/models/ and the frozen splits in ml/data/processed/, so every published
number derives from the model that actually serves.

Fairness: held-out pairs grouped by baseline_PTGENDER_encoded, metrics at both stored thresholds.
Signal check: the full 16-feature model versus a baseline-only 7-feature model (baseline volumes,
MMSE, demographics) trained with the same LightGBM settings and folds. CV numbers are uncalibrated
fold models for both, so the comparison is like-for-like; the full-model test number is the shipped
artifact's own held-out AUC.

    ml/.venv311/Scripts/python.exe ml/scripts/evaluate_fusion_fairness_and_signal.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FAIR_OUT = REPORTS / "fusion_adni_fairness_by_gender.csv"
SIGNAL_OUT = REPORTS / "fusion_adni_prospective_signal_check.csv"
SEED = 42

BASELINE_COLS = [
    "baseline_Hippocampus_norm", "baseline_Ventricles_norm", "baseline_Entorhinal_norm",
    "baseline_MMSCORE", "baseline_AGE", "baseline_PTGENDER_encoded", "baseline_PTEDUCAT",
]
# Identical to the configuration re-scored in evaluate_fusion_model_selection.py, so the signal
# check's full-model CV figure reproduces the bake-off number rather than a second, differently
# tuned estimate of the same quantity.
PARAMS = dict(learning_rate=0.05, max_depth=4, num_leaves=31, n_estimators=300,
              class_weight="balanced", random_state=SEED, deterministic=True,
              force_row_wise=True, verbose=-1)


def rates(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    sensitivity = tp / (tp + fn) if (tp + fn) else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")
    f1 = 2 * precision * sensitivity / (precision + sensitivity) if (precision + sensitivity) else float("nan")
    return {"accuracy": 100 * (tp + tn) / len(y), "precision": 100 * precision,
            "sensitivity": 100 * sensitivity, "specificity": 100 * specificity, "f1": 100 * f1}


def fairness(model, schema, test: pd.DataFrame) -> None:
    cols = schema["feature_cols"]
    y = test["label"].to_numpy(int)
    p = model.predict_proba(test[cols].astype(float))[:, 1]
    thresholds = {
        "f1_tuned (shipped)": float(schema["thresholds"]["f1_tuned"]),
        "sensitivity_targeted": float(schema["thresholds"]["sensitivity_targeted_85pct"]),
    }
    rows = []
    for name, t in thresholds.items():
        for group in sorted(test["baseline_PTGENDER_encoded"].dropna().unique()):
            m = (test["baseline_PTGENDER_encoded"] == group).to_numpy()
            if m.sum() == 0:
                continue
            r = rates(y[m], p[m], t)
            rows.append({"threshold": name, "threshold_value": round(t, 4),
                         "group": f"PTGENDER_encoded={int(group)}", "n": int(m.sum()),
                         "n_positive": int(y[m].sum()),
                         **{k: round(v, 2) for k, v in r.items()},
                         "roc_auc": round(100 * roc_auc_score(y[m], p[m]), 2)})
    with FAIR_OUT.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("fairness:")
    for r in rows:
        print(f"  {r['threshold']:<22} {r['group']:<24} n={r['n']:>3} AUC={r['roc_auc']:.2f} "
              f"acc={r['accuracy']:.2f} sens={r['sensitivity']:.2f} spec={r['specificity']:.2f}")


def signal_check(model, schema, train: pd.DataFrame, test: pd.DataFrame) -> None:
    y_train = train["label"].to_numpy(int)
    y_test = test["label"].to_numpy(int)
    groups = train["RID"].to_numpy()
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
                 .split(train, y_train, groups))

    cv = {}
    for name, cols in (("full_16_features", schema["feature_cols"]), ("baseline_only_7_features", BASELINE_COLS)):
        scores = []
        for tr, va in folds:
            m = LGBMClassifier(**PARAMS).fit(train.iloc[tr][cols].astype(float), y_train[tr])
            scores.append(roc_auc_score(y_train[va], m.predict_proba(train.iloc[va][cols].astype(float))[:, 1]))
        cv[name] = 100 * float(np.mean(scores))

    baseline = LGBMClassifier(**PARAMS).fit(train[BASELINE_COLS].astype(float), y_train)
    baseline_test = 100 * roc_auc_score(y_test, baseline.predict_proba(test[BASELINE_COLS].astype(float))[:, 1])
    full_test = 100 * roc_auc_score(y_test, model.predict_proba(test[schema["feature_cols"]].astype(float))[:, 1])

    rows = [
        {"model": "full_model", "n_features": 16, "cv_auc": round(cv["full_16_features"], 2),
         "test_auc": round(full_test, 2),
         "notes": "test AUC from the shipped calibrated artifact; CV is uncalibrated LightGBM folds"},
        {"model": "baseline_only", "n_features": 7, "cv_auc": round(cv["baseline_only_7_features"], 2),
         "test_auc": round(baseline_test, 2),
         "notes": "baseline volumes, MMSE, age, sex, education; identical folds and settings as the full model"},
    ]
    with SIGNAL_OUT.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("signal check:")
    for r in rows:
        print(f"  {r['model']:<14} {r['n_features']:>2} features  CV AUC {r['cv_auc']:.2f}  test AUC {r['test_auc']:.2f}")


def main() -> int:
    artifact = joblib.load(ROOT / "models" / "fusion_adni_v2.joblib")
    model = artifact["model"] if isinstance(artifact, dict) and "model" in artifact else artifact
    schema = json.loads((ROOT / "models" / "fusion_adni_v2_schema.json").read_text())
    train = pd.read_csv(ROOT / "data" / "processed" / "adni_train_val.csv")
    test = pd.read_csv(ROOT / "data" / "processed" / "adni_test.csv")
    fairness(model, schema, test)
    signal_check(model, schema, train, test)
    print("wrote", FAIR_OUT, "and", SIGNAL_OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
