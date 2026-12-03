"""Missingness robustness of fusion_adni_v2, measured on the shipped artifact.

Blanks a share of feature values at random, median-imputes using training medians, and scores the
held-out pairs. Each level is repeated over several draws so the number is not a single mask.
Metrics are reported at the shipped threshold (f1_tuned) and at the sensitivity-targeted threshold.

    ml/.venv311/Scripts/python.exe ml/scripts/evaluate_fusion_missingness.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "fusion_adni_missingness_robustness.csv"
LEVELS = [0.0, 0.05, 0.15, 0.30]
DRAWS = 20
SEED = 42


def metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    f1 = 2 * precision * sensitivity / (precision + sensitivity) if (precision + sensitivity) else float("nan")
    return {
        "accuracy": 100 * (tp + tn) / len(y),
        "precision": 100 * precision,
        "sensitivity": 100 * sensitivity,
        "specificity": 100 * specificity,
        "f1": 100 * f1,
    }


def main() -> int:
    artifact = joblib.load(ROOT / "models" / "fusion_adni_v2.joblib")
    model = artifact["model"] if isinstance(artifact, dict) and "model" in artifact else artifact
    schema = json.loads((ROOT / "models" / "fusion_adni_v2_schema.json").read_text())
    cols = schema["feature_cols"]
    thresholds = {
        "f1_tuned (shipped)": float(schema["thresholds"]["f1_tuned"]),
        "sensitivity_targeted": float(schema["thresholds"]["sensitivity_targeted_85pct"]),
    }

    train = pd.read_csv(ROOT / "data" / "processed" / "adni_train_val.csv")
    test = pd.read_csv(ROOT / "data" / "processed" / "adni_test.csv")
    medians = train[cols].median().to_numpy()
    X = test[cols].astype(float).to_numpy()
    y = test["label"].to_numpy(int)
    rng = np.random.default_rng(SEED)

    rows = []
    for level in LEVELS:
        draws = 1 if level == 0 else DRAWS
        collected = {name: [] for name in thresholds}
        aucs = []
        for _ in range(draws):
            Xd = X.copy()
            if level:
                mask = rng.random(Xd.shape) < level
                Xd[mask] = np.take(medians, np.where(mask)[1])
            p = model.predict_proba(pd.DataFrame(Xd, columns=cols))[:, 1]
            aucs.append(100 * roc_auc_score(y, p))
            for name, t in thresholds.items():
                collected[name].append(metrics(y, p, t))
        for name in thresholds:
            mean = {k: float(np.mean([d[k] for d in collected[name]])) for k in collected[name][0]}
            rows.append({"missing_pct": round(level * 100, 2), "n_draws": draws,
                         "threshold": name, "threshold_value": round(thresholds[name], 4),
                         "roc_auc": round(float(np.mean(aucs)), 2),
                         **{k: round(v, 2) for k, v in mean.items()}})

    with OUT.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'missing':>8} {'threshold':>22} {'AUC':>6} {'acc':>6} {'prec':>6} {'sens':>6} {'spec':>6}")
    for r in rows:
        print(f"{r['missing_pct']:>7}% {r['threshold']:>22} {r['roc_auc']:>6.2f} {r['accuracy']:>6.2f} "
              f"{r['precision']:>6.2f} {r['sensitivity']:>6.2f} {r['specificity']:>6.2f}")
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
