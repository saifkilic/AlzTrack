"""Stage model v4 experiment: extra FreeSurfer regions and an ordinal objective.

Frozen comparison against the shipped stage model (cross_sectional_adni_v3: 67.61% accuracy,
macro-F1 0.670, MCI recall 74.6%) on the notebook-10 split, rebuilt here and asserted identical.

Arms, all on the same 9,756-visit cohort and the same 80/20 subject-grouped split:

  A  nominal 7-feature   - the shipped configuration, re-fitted as a baseline check
  B  ordinal 7-feature   - cumulative binary models: CN vs {MCI,AD}, then {CN,MCI} vs AD
  C  ordinal + regions   - B plus thickness/volume measures from UCSFFSX51
  D  nominal + regions   - A plus the same measures

The extra regions exist only in UCSFFSX51 (4,896 visits, 1,067 subjects; ~12% of this cohort), so
C and D are scored twice: over the full test set with train-median imputation plus an availability
indicator, and restricted to the test visits where the regions were actually measured, with A and B
scored on that same subset for a paired read.

    ml/.venv311/Scripts/python.exe ml/scripts/stage_v4_experiment.py
"""
from __future__ import annotations

import csv
import joblib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import (  # noqa: E402
    ADNI_CONFIG, assemble_cross_sectional_features, encode_gender_cross_sectional,
    filter_complete_cases_cross_sectional, normalize_volumes_cross_sectional,
)
from labeling import build_stage_labels  # noqa: E402
from splitting import get_group_kfold_splits, get_holdout_split  # noqa: E402

REPORTS = ROOT / "reports"
SEED = 42
STAGE_NAMES = {0: "Normal", 1: "MCI", 2: "Alzheimer's-consistent"}
# Shipped stage configuration, from cross_sectional_adni_v3_schema.json.
SHIPPED = dict(learning_rate=0.05, max_depth=3, min_child_weight=5, n_estimators=300,
               random_state=SEED, eval_metric="mlogloss")
SHIPPED_WEIGHTS = {0: 1.0, 1: 1.5, 2: 1.5}


def load_cohort() -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    clean = pd.read_csv(ROOT / "data" / "interim" / "adni_clean.csv", low_memory=False)
    labeled, _ = build_stage_labels(clean, cdr_col="CDGLOBAL", verbose=False)
    # Same three steps as build_cross_sectional_features(), but the visit date is carried through
    # the complete-case filter so the UCSFFSX51 regions can be joined per visit.
    complete, _ = filter_complete_cases_cross_sectional(labeled, ADNI_CONFIG, verbose=False)
    dates = pd.to_datetime(complete["EXAMDATE_x"], errors="coerce").dt.normalize().reset_index(drop=True)
    complete = normalize_volumes_cross_sectional(complete, ADNI_CONFIG)
    complete = encode_gender_cross_sectional(complete, ADNI_CONFIG, verbose=False)
    df, feature_cols = assemble_cross_sectional_features(complete, ADNI_CONFIG, label_col="stage_encoded")
    assert len(dates) == len(df)
    df = df.reset_index(drop=True)
    df["_visit_date"] = dates.to_numpy()

    saved = pd.read_csv(ROOT / "data" / "processed" / "adni_cross_sectional_features.csv")
    assert len(df) == len(saved) == 9756, (len(df), len(saved))
    assert df["RID"].tolist() == saved["RID"].tolist(), "rebuilt cohort order differs from the saved one"
    for col in feature_cols:
        assert np.allclose(df[col].to_numpy(float), saved[col].to_numpy(float), equal_nan=True), col
    print(f"cohort rebuilt and verified identical to the saved table: {len(df)} visits, "
          f"{df['RID'].nunique()} subjects")
    return df, feature_cols, clean


def add_regions(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    fs = pd.read_csv(ROOT / "data" / "raw" / "adni" / "UCSFFSX51.csv", low_memory=False)
    dd = pd.read_csv(ROOT / "data" / "raw" / "adni" / "DATADIC.csv", low_memory=False)
    names = (dd[dd.TBLNAME == "UCSFFSL51"][["FLDNAME", "TEXT"]]
             .drop_duplicates("FLDNAME").set_index("FLDNAME")["TEXT"])

    def code_for(text: str) -> str | None:
        hit = [c for c, t in names.items() if isinstance(t, str) and text.lower() in t.lower()]
        return hit[0] if hit else None

    wanted = {
        "LeftEntorhinal_thickness": "Thickness Average (aparc.stats) of LeftEntorhinal",
        "RightEntorhinal_thickness": "Thickness Average (aparc.stats) of RightEntorhinal",
        "LeftInferiorTemporal_thickness": "Thickness Average (aparc.stats) of LeftInferiorTemporal",
        "RightInferiorTemporal_thickness": "Thickness Average (aparc.stats) of RightInferiorTemporal",
        "LeftMiddleTemporal_thickness": "Thickness Average (aparc.stats) of LeftMiddleTemporal",
        "RightMiddleTemporal_thickness": "Thickness Average (aparc.stats) of RightMiddleTemporal",
        "LeftFusiform_thickness": "Thickness Average (aparc.stats) of LeftFusiform",
        "RightFusiform_thickness": "Thickness Average (aparc.stats) of RightFusiform",
        "LeftAmygdala_volume": "Subcortical Volume (aseg.stats) of LeftAmygdala",
        "RightAmygdala_volume": "Subcortical Volume (aseg.stats) of RightAmygdala",
    }
    picks = {k: code_for(v) for k, v in wanted.items()}
    picks = {k: v for k, v in picks.items() if v}
    print("extra region codes:", picks)

    fs["EXAMDATE"] = pd.to_datetime(fs["EXAMDATE"], errors="coerce").dt.normalize()
    region = fs[["RID", "EXAMDATE"] + list(picks.values())].copy()
    region = region.dropna(subset=["RID", "EXAMDATE"]).drop_duplicates(["RID", "EXAMDATE"])
    region = region.rename(columns=picks)

    df = df.merge(region, left_on=["RID", "_visit_date"], right_on=["RID", "EXAMDATE"], how="left")
    cols = list(picks.values())
    df = df.drop(columns=[c for c in ("EXAMDATE",) if c in df.columns])
    print("region coverage in cohort:", {c: round(df[c].notna().mean(), 3) for c in cols})
    return df, cols


def metrics(y: np.ndarray, pred: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    recall = {STAGE_NAMES[i]: cm[i, i] / cm[i].sum() if cm[i].sum() else float("nan")
              for i in range(3)}
    out = {"accuracy": 100 * (pred == y).mean(),
           "macro_f1": 100 * f1_score(y, pred, average="macro", zero_division=0)}
    try:
        out["macro_auc_ovr"] = 100 * roc_auc_score(y, proba, multi_class="ovr", average="macro")
    except ValueError:
        out["macro_auc_ovr"] = float("nan")
    for k, v in recall.items():
        out[f"recall_{k}"] = 100 * v
    return out, cm


def fit_nominal(X: pd.DataFrame, y: np.ndarray) -> XGBClassifier:
    model = XGBClassifier(objective="multi:softprob", num_class=3, **SHIPPED)
    w = pd.Series(y).map(SHIPPED_WEIGHTS).to_numpy(float)
    model.fit(X, y, sample_weight=w)
    return model


ORDINAL_PARAMS = {k: v for k, v in SHIPPED.items() if k != "eval_metric"}


def fit_ordinal(X: pd.DataFrame, y: np.ndarray) -> tuple[XGBClassifier, XGBClassifier]:
    low = XGBClassifier(eval_metric="logloss", **ORDINAL_PARAMS)     # CN vs {MCI, AD}
    high = XGBClassifier(eval_metric="logloss", **ORDINAL_PARAMS)    # {CN, MCI} vs AD
    low.fit(X, (y >= 1).astype(int))
    high.fit(X, (y >= 2).astype(int))
    return low, high


def ordinal_proba(pair, X: pd.DataFrame) -> np.ndarray:
    low, high = pair
    p_low = low.predict_proba(X)[:, 1]
    p_high = high.predict_proba(X)[:, 1]
    return np.column_stack([1 - p_low, p_low * (1 - p_high), p_low * p_high])


def cv_summary(X: pd.DataFrame, y: np.ndarray, folds, kind: str) -> dict[str, float]:
    accs, mci = [], []
    for tr, va in folds:
        Xtr, Xva, ytr, yva = X.iloc[tr], X.iloc[va], y[tr], y[va]
        if kind == "nominal":
            proba = fit_nominal(Xtr, ytr).predict_proba(Xva)
        else:
            proba = ordinal_proba(fit_ordinal(Xtr, ytr), Xva)
        pred = proba.argmax(axis=1)
        accs.append(100 * (pred == yva).mean())
        m = yva == 1
        mci.append(100 * (pred[m] == 1).mean())
    return {"cv_accuracy_mean": float(np.mean(accs)), "cv_accuracy_sd": float(np.std(accs)),
            "cv_mci_recall_mean": float(np.mean(mci)), "cv_mci_recall_sd": float(np.std(mci))}


def main() -> int:
    df, core, clean = load_cohort()
    df, regions = add_regions(df)
    y = df["stage_encoded"].to_numpy(int)

    train_idx, test_idx = get_holdout_split(df, id_col="RID", label_col="stage_encoded",
                                            test_size=0.2, random_state=42)
    train, test = df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)
    saved_test = pd.read_csv(ROOT / "data" / "processed" / "adni_cross_sectional_test.csv")
    assert set(test["RID"]) == set(saved_test["RID"]), "test subjects differ from the saved split"
    print(f"split verified against the saved one: train {len(train)}, test {len(test)}, "
          f"{test['RID'].nunique()} test subjects")

    medians = train[regions].median()
    extra_cols = []
    for c in regions:
        name = f"{c}_imputed"
        train[name] = train[c].fillna(medians[c])
        test[name] = test[c].fillna(medians[c])
        extra_cols.append(name)
    train["regions_measured"] = train[regions].notna().any(axis=1).astype(int)
    test["regions_measured"] = test[regions].notna().any(axis=1).astype(int)
    extra_cols.append("regions_measured")

    y_train, y_test = train["stage_encoded"].to_numpy(int), test["stage_encoded"].to_numpy(int)
    measured = test["regions_measured"].to_numpy(bool)
    print(f"test visits with regions measured: {measured.sum()} of {len(test)}")

    folds = get_group_kfold_splits(train, id_col="RID", label_col="stage_encoded", n_splits=5)
    arms = {
        "A_nominal_7": (core, "nominal"),
        "B_ordinal_7": (core, "ordinal"),
        "C_ordinal_regions": (core + extra_cols, "ordinal"),
        "D_nominal_regions": (core + extra_cols, "nominal"),
    }

    rows, cm_rows = [], []

    # Reference point: the artifact the backend actually loads, scored on this same test split.
    shipped = joblib.load(ROOT / "models" / "cross_sectional_adni_v3.joblib")["model"]
    shipped_schema = json.loads((ROOT / "models" / "cross_sectional_adni_v3_schema.json").read_text())
    shipped_proba = shipped.predict_proba(test[shipped_schema["feature_cols"]].astype(float))
    m, cm = metrics(y_test, shipped_proba.argmax(1), shipped_proba)
    rows.append({"arm": "shipped_artifact", "objective": "nominal", "features": 7,
                 "scope": "full_test", "n": len(test), **{k: round(v, 2) for k, v in m.items()},
                 "cv_accuracy_mean": "", "cv_accuracy_sd": "", "cv_mci_recall_mean": "",
                 "cv_mci_recall_sd": ""})
    cm_rows.append({"arm": "shipped_artifact", "true_label": "all", "cm": json.dumps(cm.tolist())})
    print(f"shipped_artifact    acc {m['accuracy']:.1f}  macroF1 {m['macro_f1']:.1f}  "
          f"MCI recall {m['recall_MCI']:.1f}")

    predictions = {}
    for name, (cols, kind) in arms.items():
        Xtr, Xte = train[cols].astype(float), test[cols].astype(float)
        if kind == "nominal":
            proba = fit_nominal(Xtr, y_train).predict_proba(Xte)
        else:
            proba = ordinal_proba(fit_ordinal(Xtr, y_train), Xte)
        pred = proba.argmax(axis=1)
        predictions[name] = (pred, proba)
        for scope, mask in (("full_test", np.ones(len(test), bool)), ("regions_measured", measured)):
            m, cm = metrics(y_test[mask], pred[mask], proba[mask])
            rows.append({"arm": name, "objective": kind, "features": len(cols), "scope": scope,
                         "n": int(mask.sum()), **{k: round(v, 2) for k, v in m.items()},
                         **{k: round(v, 2) for k, v in cv_summary(
                             train[cols].astype(float), y_train, folds, kind).items()}})
            if scope == "full_test":
                cm_rows.append({"arm": name, "true_label": "all", "cm": json.dumps(cm.tolist())})
        print(f"{name:<20} acc {rows[-2]['accuracy']:.1f}  macroF1 {rows[-2]['macro_f1']:.1f}  "
              f"MCI recall {rows[-2]['recall_MCI']:.1f}  macroAUC {rows[-2]['macro_auc_ovr']:.1f}  "
              f"| measured-subset acc {rows[-1]['accuracy']:.1f} MCI {rows[-1]['recall_MCI']:.1f} (n={rows[-1]['n']})")

    with (REPORTS / "stage_v4_experiment.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (REPORTS / "stage_v4_confusion_matrices.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(cm_rows[0]))
        writer.writeheader()
        writer.writerows(cm_rows)
    with (REPORTS / "stage_v4_region_coverage.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["feature", "non_null_rows_cohort", "cohort_rows", "coverage_pct"])
        for c in regions:
            writer.writerow([c, int(df[c].notna().sum()), len(df),
                             round(100 * df[c].notna().mean(), 2)])

    print("wrote stage_v4_experiment.csv, stage_v4_confusion_matrices.csv, stage_v4_region_coverage.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
