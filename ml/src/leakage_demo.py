"""
ml/src/leakage_demo.py   (Week 1, step 2)

Shows WHY the group-aware protocol matters, with three experiments:
  A. Same model, same data: random row-level CV vs subject-grouped CV (ADNI + OASIS-2).
  B. CDR ablation on OASIS-2: CDR as an input feature inflates the score.
  C. Shuffled-label test: permute the labels, train under the grouped split.
     AUC must collapse to ~0.5. If it does not, the pipeline leaks.

Run from ml/src:   python leakage_demo.py
Outputs:           ../reports/leakage_demo.csv, ../reports/leakage_demo.png
Expected inputs:   ../data/processed/adni_train_val.csv   (never the frozen adni_test.csv)
                   ../data/interim/oasis2_pairs.csv       (baseline_*/followup_* columns, label; CDR already dropped)
                   ../data/interim/oasis2_clean.csv       (CDR is joined back from here by MRI ID)
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:  # keeps the script runnable without lightgbm
    HAS_LGBM = False

ADNI_ID, ADNI_LABEL = "RID", "label"
ADNI_FEATURES = [
    "baseline_Hippocampus_norm", "baseline_Ventricles_norm", "baseline_Entorhinal_norm",
    "baseline_MMSCORE", "Hippocampus_delta", "Ventricles_delta", "Entorhinal_delta",
    "MMSE_delta", "interval_years", "Hippocampus_rate", "Ventricles_rate",
    "Entorhinal_rate", "MMSE_rate", "baseline_AGE", "baseline_PTGENDER_encoded",
    "baseline_PTEDUCAT",
]
OASIS_ID = "Subject ID"
SEEDS = (0, 1, 2)


def gbm():
    if HAS_LGBM:
        return LGBMClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, num_leaves=15,
                              class_weight="balanced", random_state=0, verbose=-1)
    return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, class_weight="balanced",
                                          random_state=0)


def logreg():
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))


def forest():
    return RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=0, n_jobs=-1)


def make_splits(y, groups, mode, seed, n_splits=5):
    dummy = np.zeros(len(y))
    if mode == "random":
        return list(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(dummy, y))
    return list(StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(dummy, y, groups))


def shared_subjects(splits, groups):
    """Mean number of subjects that sit in BOTH train and validation, per fold."""
    groups = np.asarray(groups)
    return float(np.mean([len(set(groups[tr]) & set(groups[va])) for tr, va in splits]))


def oof_auc(X, y, groups, model_fn, mode, seed):
    X = X.reset_index(drop=True)
    y = np.asarray(y)
    splits = make_splits(y, groups, mode, seed)
    oof = np.zeros(len(y))
    for tr, va in splits:
        m = model_fn()
        m.fit(X.iloc[tr], y[tr])
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
    return roc_auc_score(y, oof), shared_subjects(splits, groups)


def run_condition(dataset, model_name, model_fn, X, y, groups, mode, label, shuffle=False):
    aucs, shared = [], []
    for s in SEEDS:
        yy = np.random.default_rng(1000 + s).permutation(np.asarray(y)) if shuffle else y
        a, sh = oof_auc(X, yy, groups, model_fn, mode, s)
        aucs.append(a)
        shared.append(sh)
    return {"dataset": dataset, "model": model_name, "condition": label, "split": mode,
            "auc_mean": round(float(np.mean(aucs)), 3), "auc_sd": round(float(np.std(aucs)), 3),
            "subjects_shared_train_val": round(float(np.mean(shared)), 1)}


def adni_experiments(path):
    df = pd.read_csv(path)
    missing = [c for c in [ADNI_ID, ADNI_LABEL] + ADNI_FEATURES if c not in df.columns]
    if missing:
        raise KeyError(f"{path}: missing columns {missing}. Edit ADNI_ID/ADNI_LABEL/ADNI_FEATURES at the top.")
    df = df.dropna(subset=ADNI_FEATURES + [ADNI_LABEL]).reset_index(drop=True)
    X, y, g = df[ADNI_FEATURES], df[ADNI_LABEL].values, df[ADNI_ID].values
    rows = []
    for mode in ("random", "group"):
        rows.append(run_condition("ADNI", "GBM", gbm, X, y, g, mode, "all features"))
    rows.append(run_condition("ADNI", "GBM", gbm, X, y, g, "group", "SHUFFLED labels", shuffle=True))
    return rows


def load_oasis(path, clean_path=None):
    """oasis2_pairs.csv has CDR deliberately dropped (notebook 03). For the CDR ablation we join the raw CDR
    back in from oasis2_clean.csv using the MRI IDs. The pairs file's own `label` is used as is."""
    d = pd.read_csv(path)
    if "baseline_CDR" not in d.columns or "followup_CDR" not in d.columns:
        if not clean_path or not os.path.exists(clean_path):
            raise FileNotFoundError(f"CDR columns not in {path} and {clean_path} not found to join them from")
        c = pd.read_csv(clean_path)[["MRI ID", "CDR"]].drop_duplicates("MRI ID")
        d = d.merge(c.rename(columns={"MRI ID": "baseline_MRI ID", "CDR": "baseline_CDR"}), on="baseline_MRI ID", how="left")
        d = d.merge(c.rename(columns={"MRI ID": "followup_MRI ID", "CDR": "followup_CDR"}), on="followup_MRI ID", how="left")
    need = [OASIS_ID, "label", "baseline_Age", "baseline_EDUC", "baseline_MMSE", "baseline_nWBV", "baseline_eTIV",
            "baseline_M/F", "baseline_CDR", "followup_CDR", "followup_MMSE", "followup_nWBV"]
    missing = [c for c in need if c not in d.columns]
    if missing:
        raise KeyError(f"{path}: missing columns {missing}. Columns present: {list(d.columns)}")
    n0 = len(d)
    d = d.dropna(subset=need).reset_index(drop=True)
    print(f"OASIS-2: {len(d)}/{n0} pairs kept, {d[OASIS_ID].nunique()} subjects, {int(d['label'].sum())} converted")
    d["nWBV_delta"] = d["followup_nWBV"] - d["baseline_nWBV"]
    d["MMSE_delta"] = d["followup_MMSE"] - d["baseline_MMSE"]
    d["sex"] = (d["baseline_M/F"].astype(str).str.upper().str[0] == "F").astype(int)
    return d


def oasis_experiments(path, clean_path=None):
    d = load_oasis(path, clean_path)
    base = ["baseline_Age", "baseline_EDUC", "baseline_MMSE", "baseline_nWBV", "baseline_eTIV",
            "sex", "nWBV_delta", "MMSE_delta"]
    y, g = d["label"].values, d[OASIS_ID].values
    rows = []
    for mname, mfn in (("LogReg", logreg), ("RandomForest", forest)):
        for mode in ("random", "group"):
            rows.append(run_condition("OASIS-2", mname, mfn, d[base], y, g, mode, "no CDR (correct)"))
        rows.append(run_condition("OASIS-2", mname, mfn, d[base], y, g, "group", "SHUFFLED labels", shuffle=True))
        # CDR ablation. baseline_CDR = CDR as an input. followup_CDR defines the label, so it is a
        # perfect leak by construction: it shows what 'CDR as a feature' does to a reported score.
        rows.append(run_condition("OASIS-2", mname, mfn, d[base + ["baseline_CDR"]], y, g, "group",
                                  "+ baseline CDR"))
        rows.append(run_condition("OASIS-2", mname, mfn, d[base + ["followup_CDR"]], y, g, "group",
                                  "+ followup CDR (label leak)"))
    return rows


def save_plot(res, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = res.copy()
    res["name"] = res["dataset"] + " " + res["model"] + "\n" + res["condition"] + "\n(" + res["split"] + ")"
    fig, ax = plt.subplots(figsize=(max(8, 0.9 * len(res)), 5))
    colors = ["#c0392b" if (r.split == "random" or "CDR" in r.condition) else
              ("#7f8c8d" if "SHUFFLED" in r.condition else "#2e86c1") for r in res.itertuples()]
    ax.bar(range(len(res)), res["auc_mean"], yerr=res["auc_sd"], color=colors)
    ax.axhline(0.5, ls="--", c="k", lw=0.8)
    ax.set_xticks(range(len(res)))
    ax.set_xticklabels(res["name"], rotation=90, fontsize=7)
    ax.set_ylabel("Out-of-fold ROC-AUC (mean of 3 seeds)")
    ax.set_title("Leakage demonstration (red = leaky, blue = correct, grey = shuffled labels)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main(data_dir="../data", report_dir="../reports"):
    os.makedirs(report_dir, exist_ok=True)
    rows = []
    adni = os.path.join(data_dir, "processed", "adni_train_val.csv")
    oasis = os.path.join(data_dir, "interim", "oasis2_pairs.csv")
    if os.path.exists(adni):
        rows += adni_experiments(adni)
    else:
        print(f"SKIP ADNI: {adni} not found")
    if os.path.exists(oasis):
        rows += oasis_experiments(oasis, os.path.join(data_dir, "interim", "oasis2_clean.csv"))
    else:
        print(f"SKIP OASIS-2: {oasis} not found")
    if not rows:
        sys.exit("Nothing ran: check data_dir.")
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(report_dir, "leakage_demo.csv"), index=False)
    save_plot(res, os.path.join(report_dir, "leakage_demo.png"))
    pd.set_option("display.width", 200)
    print(res.to_string(index=False))
    print("\nHow to read it: 'random' rows should beat the matching 'group' rows (same subject in train and "
          "validation, see subjects_shared_train_val). SHUFFLED rows must sit near 0.5. 'followup CDR' should "
          "be near 1.0. If a shuffled row is clearly above 0.5, something leaks.")


if __name__ == "__main__":
    main(*(sys.argv[1:3]))
