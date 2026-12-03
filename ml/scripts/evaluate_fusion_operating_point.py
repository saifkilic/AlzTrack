"""Evaluate fusion_adni_v2 at its shipped operating threshold on the held-out test set.

The threshold is the artifact's own `f1_tuned` value (0.2663968913968914), the one the backend
applies. Writes counts as well as rates, because a precision of 51.9% on 184 positives means
something different from 51.9% on thousands.

    ml/.venv311/Scripts/python.exe ml/scripts/evaluate_fusion_operating_point.py
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "fusion_adni_v2.joblib"
SCHEMA = ROOT / "models" / "fusion_adni_v2_schema.json"
TEST = ROOT / "data" / "processed" / "adni_test.csv"
OUT = ROOT / "reports" / "fusion_adni_operating_point.csv"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=None,
                        help="override; default is the schema's f1_tuned value")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)

    artifact = joblib.load(MODEL)
    model = artifact["model"] if isinstance(artifact, dict) and "model" in artifact else artifact
    schema = json.loads(SCHEMA.read_text())
    columns = schema["feature_cols"]
    threshold = float(args.threshold if args.threshold is not None else schema["thresholds"]["f1_tuned"])

    test = pd.read_csv(TEST)
    missing = [c for c in columns if c not in test.columns]
    if missing:
        raise SystemExit(f"test set is missing fusion features: {missing}")
    y = test["label"].to_numpy(dtype=int)
    probability = model.predict_proba(test[columns].astype(float))[:, 1]
    predicted = (probability >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    positives, negatives = int((y == 1).sum()), int((y == 0).sum())
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    sensitivity = tp / positives if positives else float("nan")
    specificity = tn / negatives if negatives else float("nan")
    accuracy = (tp + tn) / len(y)
    f1 = 2 * precision * sensitivity / (precision + sensitivity) if (precision + sensitivity) else float("nan")
    auc = roc_auc_score(y, probability)

    def metrics_at(t: float) -> dict[str, float]:
        p = (probability >= t).astype(int)
        tn_, fp_, fn_, tp_ = confusion_matrix(y, p, labels=[0, 1]).ravel()
        prec = tp_ / (tp_ + fp_) if (tp_ + fp_) else float("nan")
        sens = tp_ / positives if positives else float("nan")
        spec = tn_ / negatives if negatives else float("nan")
        f1_ = 2 * prec * sens / (prec + sens) if (prec + sens) else float("nan")
        return {"accuracy": 100 * (tp_ + tn_) / len(y), "precision": 100 * prec,
                "sensitivity": 100 * sens, "specificity": 100 * spec,
                "f1": 100 * f1_, "roc_auc": 100 * auc}

    # Regenerate the historical comparison table from the artifact, so docs and reports agree.
    comparison = {name: metrics_at(float(value)) for name, value in schema["thresholds"].items()}
    table = OUT.with_name("fusion_adni_test_metrics.csv")
    with table.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([""] + list(comparison))
        for metric in ("accuracy", "precision", "sensitivity", "specificity", "f1", "roc_auc"):
            writer.writerow([metric] + [round(comparison[name][metric], 2) for name in comparison])

    row = {
        "model": "fusion_adni_v2",
        "test_set": str(TEST.relative_to(ROOT)).replace("\\", "/"),
        "threshold": round(threshold, 6),
        "threshold_source": "schema f1_tuned",
        "n_test": int(len(y)),
        "n_positives": positives,
        "prevalence_pct": round(100 * positives / len(y), 2),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "accuracy_pct": round(100 * accuracy, 2),
        "precision_pct": round(100 * precision, 2),
        "sensitivity_pct": round(100 * sensitivity, 2),
        "specificity_pct": round(100 * specificity, 2),
        "f1_pct": round(100 * f1, 2),
        "roc_auc_pct": round(100 * auc, 2),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)

    print(f"threshold {threshold:.6f} on {len(y)} test pairs ({positives} positive, "
          f"{100 * positives / len(y):.1f}%)")
    print(f"  TP {tp}  FP {fp}  TN {tn}  FN {fn}")
    print(f"  precision {100 * precision:.2f}%  sensitivity {100 * sensitivity:.2f}%  "
          f"specificity {100 * specificity:.2f}%")
    print(f"  accuracy {100 * accuracy:.2f}%  F1 {100 * f1:.2f}%  ROC-AUC {100 * auc:.2f}%")
    print(f"wrote {out} and {table}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
