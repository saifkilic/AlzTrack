"""Regenerate the stage metric tables from the shipped artifact.

The three saved tables (cross_sectional_test_metrics.csv, cross_sectional_per_class_recall.csv,
cross_sectional_confusion_matrix.csv) are what the brief and the defence figures quote, so they
have to describe the model that actually ships: models/cross_sectional_adni_v3.joblib, scored on
the frozen held-out test set in data/processed/adni_cross_sectional_test.csv.

    ml/.venv311/Scripts/python.exe ml/scripts/regenerate_stage_metrics.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
sys.stdout.reconfigure(errors="replace")

STAGE_NAMES = {0: "Normal", 1: "MCI", 2: "Alzheimer's-consistent"}


def main() -> int:
    artifact = joblib.load(ROOT / "models" / "cross_sectional_adni_v3.joblib")
    model = artifact["model"] if isinstance(artifact, dict) else artifact
    schema = json.loads((ROOT / "models" / "cross_sectional_adni_v3_schema.json").read_text())
    cols, label = schema["feature_cols"], schema["label_col"]

    test = pd.read_csv(ROOT / "data" / "processed" / "adni_cross_sectional_test.csv")
    missing = [c for c in cols + [label] if c not in test.columns]
    assert not missing, f"test set is missing columns {missing}"
    assert not test[cols].isna().any().any(), "test set has NaN features"

    y = test[label].to_numpy(int)
    proba = model.predict_proba(test[cols].astype(float))
    pred = proba.argmax(axis=1)
    assert len(y) == len(pred) == 1951, len(y)

    names = [STAGE_NAMES[i] for i in range(3)]
    metrics = pd.Series({
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "macro_precision": precision_score(y, pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y, pred, average="macro", zero_division=0),
        "macro_roc_auc_ovr": roc_auc_score(y, proba, multi_class="ovr", average="macro"),
    }, name="value")
    metrics.to_csv(REPORTS / "cross_sectional_test_metrics.csv", header=True)

    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    per_class = cm.diagonal() / cm.sum(axis=1)
    pd.DataFrame({"recall": per_class}, index=names).to_csv(
        REPORTS / "cross_sectional_per_class_recall.csv")
    pd.DataFrame(cm, index=names, columns=names).to_csv(
        REPORTS / "cross_sectional_confusion_matrix.csv")

    print(f"test rows {len(y)} from {test['RID'].nunique()} subjects")
    print("class counts:", {names[i]: int((y == i).sum()) for i in range(3)})
    print("confusion matrix:\n", cm)
    print(f"accuracy {100 * metrics['accuracy']:.2f}  macro-F1 {100 * metrics['macro_f1']:.2f}  "
          f"macro-precision {100 * metrics['macro_precision']:.2f}  "
          f"macro-recall {100 * metrics['macro_recall']:.2f}  "
          f"macro-AUC {100 * metrics['macro_roc_auc_ovr']:.2f}")
    print("per-class recall:", {names[i]: round(100 * per_class[i], 2) for i in range(3)})
    print("wrote cross_sectional_test_metrics.csv, cross_sectional_per_class_recall.csv, "
          "cross_sectional_confusion_matrix.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
