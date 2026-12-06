"""
ml/src/stage_metrics_ci.py

Subject-level bootstrap confidence intervals for the SHIPPED ADNI stage model's frozen test metrics.

`reports/cross_sectional_test_metrics.csv` holds point estimates only (accuracy 0.676, macro-F1 0.670,
macro-AUC-OVR 0.849). A reviewer's first question about 67.6% is "how stable is that?", which a point
estimate cannot answer. This script re-scores the frozen test table with the frozen artifact — no refit,
no threshold change, no model selection — and adds 95% percentile CIs from a bootstrap that resamples
SUBJECTS with replacement, keeping all of a subject's visits together (the same unit of resampling as
the survival C-index CI).

The recomputed point estimates must reproduce the saved table; the script exits non-zero if they do not,
so a silent artifact/table drift is caught rather than averaged into the CIs.

Run from ml/src:   python stage_metrics_ci.py [n_boot]
Output:            ../reports/cross_sectional_test_metrics_ci.csv
"""
from __future__ import annotations

import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

STAGE_MODEL = "cross_sectional_adni_v3"
TEST_TABLE = "adni_cross_sectional_test.csv"
METRICS = ("accuracy", "macro_f1", "macro_precision", "macro_recall", "macro_roc_auc_ovr")
TOLERANCE = 1e-5          # saved table is rounded to 6 dp


def load_frozen(model_dir: str, model_name: str = STAGE_MODEL):
    """Return (estimator, schema) for a saved stage artifact, unwrapping a dict payload if present."""
    schema = json.load(open(os.path.join(model_dir, f"{model_name}_schema.json"), encoding="utf-8"))
    artifact = joblib.load(os.path.join(model_dir, f"{model_name}.joblib"))
    if isinstance(artifact, dict):
        for key in ("model", "estimator", "pipeline"):
            if key in artifact:
                artifact = artifact[key]
                break
        else:
            raise SystemExit(f"{model_name}.joblib is a dict without a model/estimator/pipeline key: "
                             f"{sorted(artifact)}")
    return artifact, schema


def point_metrics(y: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    """The five headline metrics, computed from probabilities so predictions match the artifact's rule."""
    pred = proba.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "macro_precision": float(precision_score(y, pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y, pred, average="macro", zero_division=0)),
        "macro_roc_auc_ovr": float(roc_auc_score(y, proba, multi_class="ovr", average="macro")),
    }


def bootstrap_ci(y: np.ndarray, proba: np.ndarray, groups: np.ndarray,
                 n_boot: int = 1000, seed: int = 42, ci: float = 95.0):
    """Percentile CIs resampling subjects (not visits) with replacement.

    Returns (intervals, n_effective). A resample that loses a class is skipped: macro-AUC-OVR is
    undefined without all three stages, and a CI that silently mixes two definitions of the metric is
    worse than a slightly smaller effective sample. n_effective reports how many resamples were used.
    """
    groups = np.asarray(groups)
    subjects = np.unique(groups)
    rows_of = {s: np.flatnonzero(groups == s) for s in subjects}
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {m: [] for m in METRICS}
    for _ in range(n_boot):
        pick = rng.choice(subjects, size=len(subjects), replace=True)
        rows = np.concatenate([rows_of[s] for s in pick])
        y_b, p_b = y[rows], proba[rows]
        if len(np.unique(y_b)) < proba.shape[1]:
            continue
        for name, value in point_metrics(y_b, p_b).items():
            draws[name].append(value)
    lo, hi = (100 - ci) / 2, 100 - (100 - ci) / 2
    intervals = {m: (float(np.percentile(v, lo)), float(np.percentile(v, hi))) for m, v in draws.items()}
    return intervals, len(draws["accuracy"])


def main(data_dir: str = "../data", report_dir: str = "../reports", model_dir: str = "../models",
         n_boot: int = 1000) -> int:
    os.makedirs(report_dir, exist_ok=True)
    model, schema = load_frozen(model_dir)
    features = list(schema["feature_cols"])
    label_col = schema.get("label_col", "stage_encoded")
    id_col = schema.get("id_col", "RID")

    test = pd.read_csv(os.path.join(data_dir, "processed", TEST_TABLE), low_memory=False)
    missing = [c for c in features + [label_col, id_col] if c not in test.columns]
    if missing:
        raise SystemExit(f"{TEST_TABLE} is missing columns the schema expects: {missing}")

    X, y = test[features].to_numpy(), test[label_col].astype(int).to_numpy()
    proba = model.predict_proba(X)
    # keep the probability columns in class order even if the artifact saw labels in another order
    proba = proba[:, [int(c) for c in getattr(model, "classes_", np.arange(proba.shape[1]))]]

    point = point_metrics(y, proba)
    groups = test[id_col].to_numpy()
    intervals, n_effective = bootstrap_ci(y, proba, groups, n_boot=n_boot)

    saved_path = os.path.join(report_dir, "cross_sectional_test_metrics.csv")
    saved = {}
    if os.path.exists(saved_path):
        table = pd.read_csv(saved_path)
        table.columns = ["metric", "value"] if table.shape[1] == 2 else table.columns
        saved = dict(zip(table.iloc[:, 0].astype(str), table.iloc[:, 1].astype(float)))

    rows, drift = [], []
    for name in METRICS:
        rows.append({"metric": name, "value": round(point[name], 6),
                     "ci_low": round(intervals[name][0], 6), "ci_high": round(intervals[name][1], 6),
                     "n_rows": len(test), "n_subjects": int(pd.Series(groups).nunique()),
                     "n_boot": n_effective})
        if name in saved and abs(point[name] - saved[name]) > TOLERANCE:
            drift.append(f"{name}: recomputed {point[name]:.6f} vs saved {saved[name]:.6f}")

    out_path = os.path.join(report_dir, "cross_sectional_test_metrics_ci.csv")
    pd.DataFrame(rows).to_csv(out_path, index=False)

    print(f"{len(test)} test visits / {pd.Series(groups).nunique()} subjects "
          f"({n_effective}/{n_boot} bootstrap resamples usable)")
    for r in rows:
        print(f"  {r['metric']:<20} {r['value']:.4f}  95% CI [{r['ci_low']:.4f}, {r['ci_high']:.4f}]")
    print(f"Saved: {out_path}")
    if drift:
        print("MISMATCH against the saved point estimates:", *drift, sep="\n  ")
        return 1
    print("Recomputed point estimates match reports/cross_sectional_test_metrics.csv.")
    return 0


if __name__ == "__main__":
    sys.exit(main(n_boot=int(sys.argv[1]) if len(sys.argv) > 1 else 1000))
