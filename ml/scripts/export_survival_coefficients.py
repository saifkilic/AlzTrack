"""Export the shipped CoxPH coefficients, so the brief's coefficient list has a saved source.

The brief quoted seven coefficients in prose, read from the notebook; nothing on disk held them.
They live in the fitted pipeline's CoxPHSurvivalAnalysis step, on standardised features.

    ml/.venv311/Scripts/python.exe ml/scripts/export_survival_coefficients.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "survival_coefficients.csv"


def main() -> int:
    pipeline = joblib.load(ROOT / "models" / "survival_adni_v1.joblib")
    schema = json.loads((ROOT / "models" / "survival_adni_v1_schema.json").read_text())
    features = schema["features"]
    coefs = np.asarray(pipeline.named_steps["coxphsurvivalanalysis"].coef_, dtype=float)
    if len(coefs) != len(features):
        raise SystemExit(f"coefficient count {len(coefs)} != feature count {len(features)}")

    rows = []
    for name, coef in zip(features, coefs):
        rows.append({"feature": name, "coefficient_standardised": round(float(coef), 6),
                     "direction": "lower hazard" if coef < 0 else "higher hazard",
                     "space": "log partial hazard, standardised features",
                     "model": "CoxPH (ridge, alpha=10.0)"})
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", OUT)
    for r in rows:
        print(f"  {r['feature']:<20} {r['coefficient_standardised']:+.4f}  {r['direction']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
