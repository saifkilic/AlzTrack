"""Save the per-pair SHAP example quoted in the defence brief, recomputed from the artifact.

The brief quotes one follow-up pair: interval head probability 27.7%, with top contributions
baseline ventricle +0.351, baseline entorhinal +0.341, baseline MMSE +0.304 and interval_years
-0.251. Those numbers were read off a live payload and never saved. This script recomputes exact
LightGBM TreeSHAP (pred_contrib, averaged over the calibration folds, exactly as
backend/app/services/explain.py does) for every held-out pair and records the pair that matches.

    ml/.venv311/Scripts/python.exe ml/scripts/regenerate_example_attribution.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "fusion_example_attribution.csv"
TARGET_PROB = 27.7
TARGETS = {"baseline_Ventricles_norm": 0.351, "baseline_Entorhinal_norm": 0.341,
           "baseline_MMSCORE": 0.304, "interval_years": -0.251}


def contributions(model, X: pd.DataFrame) -> np.ndarray:
    parts = []
    for calibrated in model.calibrated_classifiers_:
        raw = np.asarray(calibrated.estimator.booster_.predict(X, pred_contrib=True))
        parts.append(raw[:, :-1])
    return np.mean(parts, axis=0)


def main() -> int:
    artifact = joblib.load(ROOT / "models" / "fusion_adni_v2.joblib")
    model = artifact["model"]
    schema = json.loads((ROOT / "models" / "fusion_adni_v2_schema.json").read_text())
    cols = schema["feature_cols"]
    test = pd.read_csv(ROOT / "data" / "processed" / "adni_test.csv")
    X = test[cols].astype(float)
    proba = model.predict_proba(X)[:, 1] * 100
    contrib = contributions(model, X)

    idx_of = {c: i for i, c in enumerate(cols)}
    scored = []
    for row in range(len(test)):
        dist = abs(proba[row] - TARGET_PROB)
        dist += sum(abs(contrib[row, idx_of[f]] - v) for f, v in TARGETS.items())
        scored.append((dist, row))
    scored.sort()
    print("closest pairs (distance, RID, probability, top contributions):")
    for dist, row in scored[:5]:
        top = sorted(((c, contrib[row, i]) for c, i in idx_of.items()), key=lambda kv: -abs(kv[1]))[:4]
        print(f"  d={dist:.3f} RID={test['RID'].iloc[row]:>5} p={proba[row]:.2f}%  " +
              "  ".join(f"{c}={v:+.3f}" for c, v in top))

    _, row = scored[0]
    rid = int(test["RID"].iloc[row])
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["pair_rid", "predicted_interval_probability_pct", "feature",
                         "feature_value", "contribution_log_odds"])
        for i, c in enumerate(cols):
            writer.writerow([rid, round(float(proba[row]), 2), c,
                             round(float(X.iloc[row][c]), 6), round(float(contrib[row, i]), 4)])
    print(f"wrote {OUT} for RID {rid} (p={proba[row]:.2f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
