"""Re-run the fusion bake-off under the artifact's own CV folds.

The stored fusion_adni_model_selection.csv was written by notebook 09 during the pre-final run.
This script repeats the same comparison — the two recorded best-parameter configurations, the same
LightGBM/XGBoost weighting scheme, the same 5-fold subject-grouped splits from src/splitting.py —
and rewrites the table, so the published CV numbers and the shipped model share a protocol.

    ml/.venv311/Scripts/python.exe ml/scripts/evaluate_fusion_model_selection.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from splitting import get_group_kfold_splits  # noqa: E402

OUT = ROOT / "reports" / "fusion_adni_model_selection.csv"
SEED = 42

# Best parameters recorded by the original bake-off; re-scored, not re-searched.
LGBM_PARAMS = {"learning_rate": 0.05, "max_depth": 4, "num_leaves": 31}
XGB_PARAMS = {"learning_rate": 0.05, "max_depth": 3, "min_child_weight": 1}


def fold_auc(model, X: pd.DataFrame, y: np.ndarray, folds) -> tuple[float, list[float]]:
    scores = []
    for tr, va in folds:
        model.fit(X.iloc[tr], y[tr])
        scores.append(roc_auc_score(y[va], model.predict_proba(X.iloc[va])[:, 1]))
    return float(np.mean(scores)), [float(s) for s in scores]


def main() -> int:
    # No shuffle: get_group_kfold_splits must see the saved row order, so the folds are the ones the
    # notebook and the artifact's threshold selection used.
    train = pd.read_csv(ROOT / "data" / "processed" / "adni_train_val.csv")
    schema = json.loads((ROOT / "models" / "fusion_adni_v2_schema.json").read_text())
    cols = schema["feature_cols"]
    X, y = train[cols].astype(float), train["label"].to_numpy(int)
    folds = get_group_kfold_splits(train, id_col="RID", label_col="label", n_splits=5)

    neg, pos = int((y == 0).sum()), int((y == 1).sum())
    rows = []

    lgbm = LGBMClassifier(class_weight="balanced", n_estimators=300, random_state=SEED,
                          deterministic=True, force_row_wise=True, verbose=-1, **LGBM_PARAMS)
    auc, per_fold = fold_auc(lgbm, X, y, folds)
    rows.append({"model": "LightGBM", "cv_roc_auc": round(auc, 6),
                 "best_params": json.dumps(LGBM_PARAMS),
                 "settings": "class_weight=balanced, n_estimators=300",
                 "folds": "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42) on RID",
                 "per_fold_auc": ";".join(f"{s:.4f}" for s in per_fold)})

    xgb = XGBClassifier(scale_pos_weight=neg / pos, n_estimators=300, random_state=SEED,
                        eval_metric="logloss", **XGB_PARAMS)
    auc, per_fold = fold_auc(xgb, X, y, folds)
    rows.append({"model": "XGBoost", "cv_roc_auc": round(auc, 6),
                 "best_params": json.dumps(XGB_PARAMS),
                 "settings": f"scale_pos_weight={neg / pos:.3f}, n_estimators=300",
                 "folds": "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42) on RID",
                 "per_fold_auc": ";".join(f"{s:.4f}" for s in per_fold)})

    with OUT.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    for r in rows:
        print(f"{r['model']:<9} CV ROC-AUC {r['cv_roc_auc']:.4f}  folds: {r['per_fold_auc']}")
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
