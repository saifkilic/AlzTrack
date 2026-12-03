"""
ml/src/freeze_models.py   (Week 1, step 5)

Freezes the model artifacts so the backend can be built against them:
  env      : print Python/library versions and warn if not on the deployment Python (3.11)
  oasis    : train + save the OASIS-2 baseline (SVC, group-aware tuning) as baseline_oasis2_v1.joblib
  ranges   : add `training_ranges` (min/p1/p99/max per feature) to every *schema*.json in ../models,
             WITHOUT touching its other keys. Used by the backend's validation.py for out-of-range flags.
  smoke    : load every .joblib and score a few real training rows (catches version/schema mismatches early)

Usage (from ml/src):  python freeze_models.py env|oasis|ranges|smoke|all

Feature list discovery (so it works whatever your schema files call the key):
  1. any list-of-strings under a schema key whose name contains 'feature' or 'column'
  2. else the feature names stored inside the saved model (feature_names_in_, LightGBM feature_name_, ...)
Training data discovery: searches ../data/processed/*.csv (+ ../reports/survival_table.csv) for a file that
contains ALL the features. Files with 'test' in the name are never used. Names with 'train' are preferred.
It prints which file it used, so check that it is the right one for each model.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

DATA = "../data/processed"
MODELS = "../models"
EXTRA_CSVS = ["../reports/survival_table.csv"]       # training table of the survival model
OASIS_ID, OASIS_LABEL = "Subject ID", "label"
NON_FEATURES = {OASIS_ID, OASIS_LABEL, "cv_fold", "fold", "group"}
TARGET_PY = (3, 11)


# ----------------------------------------------------------------------------- env
def check_env():
    import platform
    print("Python", platform.python_version())
    if sys.version_info[:2] != TARGET_PY:
        print(f"WARN: docs target Python {TARGET_PY[0]}.{TARGET_PY[1]}. Build the backend/Docker image on that version "
              "and re-load every artifact there (joblib files are version-sensitive).")
    for m in ("numpy", "pandas", "sklearn", "lightgbm", "xgboost", "shap", "sksurv", "joblib"):
        try:
            mod = __import__(m)
            print(f"  {m:10s} {getattr(mod, '__version__', '?')}")
        except ImportError:
            print(f"  {m:10s} NOT INSTALLED")


# ----------------------------------------------------------------------------- OASIS baseline
def train_oasis_baseline():
    from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    d = pd.read_csv(os.path.join(DATA, "oasis2_cv.csv"))
    feats = [c for c in d.columns if c not in NON_FEATURES and pd.api.types.is_numeric_dtype(d[c])]
    d = d.dropna(subset=feats + [OASIS_LABEL]).reset_index(drop=True)
    print(f"OASIS-2 baseline: {len(d)} pairs, {d[OASIS_ID].nunique()} subjects, features = {feats}")
    y, g = d[OASIS_LABEL].values, d[OASIS_ID].values
    inner = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(d[feats], y, g))
    gs = GridSearchCV(make_pipeline(StandardScaler(), SVC(class_weight="balanced", probability=True, random_state=0)),
                      {"svc__C": [0.1, 1, 10], "svc__gamma": ["scale", 0.01, 0.1], "svc__kernel": ["rbf", "linear"]},
                      scoring="roc_auc", cv=inner, refit=True)
    gs.fit(d[feats], y)
    print(f"best params {gs.best_params_}, CV ROC-AUC {gs.best_score_:.3f} (best-of-grid, optimistic: report the nested figure)")
    os.makedirs(MODELS, exist_ok=True)
    joblib.dump(gs.best_estimator_, os.path.join(MODELS, "baseline_oasis2_v1.joblib"))
    json.dump({"model": "SVC (StandardScaler + SVC)", "features": feats, "label": "CDR increase between visits",
               "best_params": {k: str(v) for k, v in gs.best_params_.items()},
               "cv_roc_auc_best_of_grid": round(float(gs.best_score_), 3),
               "note": "protocol-level reference only; ~37 converting pairs; use nested-CV figure in the report"},
              open(os.path.join(MODELS, "baseline_oasis2_v1_schema.json"), "w"), indent=2)


# ----------------------------------------------------------------------------- discovery helpers
def _schema_features(obj):
    """First list-of-strings stored under a key containing 'feature' or 'column' (searches nested dicts)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if ("feature" in k.lower() or "column" in k.lower()) and isinstance(v, list) and v \
                    and all(isinstance(x, str) for x in v):
                return v
        for v in obj.values():
            r = _schema_features(v)
            if r:
                return r
    return None


def _model_features(model, _depth=0):
    """Feature names stored in a fitted model, looking through Pipelines and calibration wrappers."""
    if model is None or _depth > 4:
        return None
    if isinstance(model, dict):
        return _model_features(model.get("model"), _depth + 1)
    for attr in ("feature_names_in_", "feature_name_", "feature_names"):
        v = getattr(model, attr, None)
        if v is not None and len(v):
            return [str(x) for x in v]
    if hasattr(model, "steps"):
        for _, step in reversed(model.steps):
            r = _model_features(step, _depth + 1)
            if r:
                return r
    cc = getattr(model, "calibrated_classifiers_", None)
    if cc:
        return _model_features(getattr(cc[0], "estimator", None) or getattr(cc[0], "base_estimator", None), _depth + 1)
    return _model_features(getattr(model, "estimator", None), _depth + 1) if hasattr(model, "estimator") else None


def _candidate_csvs():
    paths = [p for p in glob.glob(os.path.join(DATA, "*.csv")) if "test" not in os.path.basename(p).lower()]
    paths += [p for p in EXTRA_CSVS if os.path.exists(p)]
    return sorted(paths, key=lambda p: (0 if "train" in os.path.basename(p).lower() else 1, p))


def _training_frame_for(features):
    """Returns (dataframe, path) for the first candidate CSV containing every feature, else (None, None)."""
    for p in _candidate_csvs():
        try:
            head = pd.read_csv(p, nrows=1)
        except Exception:
            continue
        if all(c in head.columns for c in features):
            return pd.read_csv(p), p
    return None, None


def _load_model(path):
    obj = joblib.load(path)
    return obj.get("model", obj) if isinstance(obj, dict) else obj


def _features_for(model_path, schema_path):
    schema = json.load(open(schema_path)) if os.path.exists(schema_path) else {}
    feats = _schema_features(schema)
    source = "schema"
    if not feats:
        feats, source = _model_features(_load_model(model_path)), "model object"
    return feats, source, schema


# ----------------------------------------------------------------------------- ranges
def add_training_ranges():
    for sp in sorted(glob.glob(os.path.join(MODELS, "*schema*.json"))):
        name = os.path.basename(sp)
        s = json.load(open(sp))
        if "training_ranges" in s:
            print(f"skip {name} (already has ranges)")
            continue
        mp = sp.replace("_schema.json", ".joblib")
        feats = _schema_features(s)
        source = "schema"
        if not feats and os.path.exists(mp):
            try:
                feats, source = _model_features(_load_model(mp)), "model object"
            except Exception as e:
                print(f"skip {name}: model could not be loaded ({type(e).__name__}: {e})")
                continue
        if not feats:
            print(f"skip {name}: no feature list found. Schema keys: {list(s.keys())}")
            continue
        d, used = _training_frame_for(feats)
        if d is None:
            print(f"skip {name}: {len(feats)} features (from {source}) but no CSV in {DATA} contains all of them. "
                  f"Missing from every file e.g.: {feats[:5]}")
            continue
        s["training_ranges"] = {f: {"min": float(d[f].min()), "p1": float(d[f].quantile(.01)),
                                    "p99": float(d[f].quantile(.99)), "max": float(d[f].max())}
                                for f in feats if pd.api.types.is_numeric_dtype(d[f])}
        json.dump(s, open(sp, "w"), indent=2)
        print(f"added training_ranges to {name}: {len(feats)} features (list from {source}), "
              f"data = {os.path.basename(used)} ({len(d)} rows)  <- check this is the training file")


# ----------------------------------------------------------------------------- smoke
def smoke_test():
    for path in sorted(glob.glob(os.path.join(MODELS, "*.joblib"))):
        name = os.path.basename(path)
        try:
            model = _load_model(path)
            feats, source, _ = _features_for(path, path.replace(".joblib", "_schema.json"))
            if not feats:
                print(f"? {name}: loads, but no feature list in schema or model")
                continue
            d, used = _training_frame_for(feats)
            if d is None:
                print(f"? {name}: loads; {len(feats)} features (from {source}) but no CSV in {DATA} has them all")
                continue
            x = d[feats].dropna().head(3)
            if hasattr(model, "predict_proba"):
                out = np.round(model.predict_proba(x), 3).tolist()
                print(f"OK {name}: predict_proba (all classes) -> {out}   [data: {os.path.basename(used)}]")
            else:
                print(f"OK {name}: predict -> {np.round(model.predict(x), 3).tolist()}   [data: {os.path.basename(used)}]")
        except Exception as e:
            print(f"FAIL {name}: {type(e).__name__}: {e}")


def main(args):
    steps = args or ["all"]
    if "env" in steps or "all" in steps: check_env()
    if "oasis" in steps or "all" in steps: train_oasis_baseline()
    if "ranges" in steps or "all" in steps: add_training_ranges()
    if "smoke" in steps or "all" in steps: smoke_test()


if __name__ == "__main__":
    main(sys.argv[1:])