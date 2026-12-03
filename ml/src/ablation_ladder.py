"""
ml/src/ablation_ladder.py   (Week 1, step 3)

Feature-ablation ladder on ADNI train/val (frozen test set is NEVER read here):
  1 MMSE only -> 2 + demographics -> 3 + baseline MRI volumes -> 4 + deltas/rates/interval.
Answers: "does the MRI actually help, beyond a cognitive score?"

Fixed hyperparameters (not tuned per rung), so differences reflect features only.
Subject-grouped 5-fold CV, same folds as splitting.get_group_kfold_splits (seed 42).
Reports per rung: ROC-AUC with subject-level bootstrap CI, paired-bootstrap difference vs the
previous rung, Brier score. Final rung: reliability curve, raw vs sigmoid-calibrated
(calibration is fitted INSIDE each training fold with group-aware inner splits).

Run from ml/src:  python ablation_ladder.py
Outputs:          ../reports/ablation_ladder.csv, ablation_reliability.png, ablation_ladder.png
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

ID, LABEL = "RID", "label"
MMSE = ["baseline_MMSCORE"]
DEMO = ["baseline_AGE", "baseline_PTGENDER_encoded", "baseline_PTEDUCAT"]
VOLS = ["baseline_Hippocampus_norm", "baseline_Ventricles_norm", "baseline_Entorhinal_norm"]
DELTAS = ["Hippocampus_delta", "Ventricles_delta", "Entorhinal_delta", "MMSE_delta", "interval_years",
          "Hippocampus_rate", "Ventricles_rate", "Entorhinal_rate", "MMSE_rate"]
LADDER = [("1 MMSE only", MMSE),
          ("2 + demographics", MMSE + DEMO),
          ("3 + baseline volumes", MMSE + DEMO + VOLS),
          ("4 + deltas/rates/interval", MMSE + DEMO + VOLS + DELTAS)]
N_BOOT = 1000


def gbm():
    if HAS_LGBM:
        return LGBMClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, num_leaves=15,
                              class_weight="balanced", random_state=0, verbose=-1)
    return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, class_weight="balanced",
                                          random_state=0)


def logreg():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(class_weight="balanced", max_iter=2000))


def oof_scores(df, feats, model_fn, calibrate=False, seed=42):
    y = df[LABEL].values
    g = df[ID].values
    X = df[feats].reset_index(drop=True)
    oof = np.zeros(len(df))
    for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, g):
        m = model_fn()
        if calibrate:
            inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=0)
                         .split(X.iloc[tr], y[tr], g[tr]))
            m = CalibratedClassifierCV(m, method="sigmoid", cv=inner)
        m.fit(X.iloc[tr], y[tr])
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
    return oof


def subject_bootstrap(y, g, scores_list, n_boot=N_BOOT, seed=0):
    """Cluster bootstrap over subjects. scores_list = list of OOF score arrays (paired)."""
    rng = np.random.default_rng(seed)
    subj = pd.Series(np.arange(len(y))).groupby(g).apply(np.array)
    ids = subj.index.to_numpy()
    out = [[] for _ in scores_list]
    for _ in range(n_boot):
        pick = rng.choice(len(ids), size=len(ids), replace=True)
        idx = np.concatenate([subj.iloc[p] for p in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        for k, s in enumerate(scores_list):
            out[k].append(roc_auc_score(y[idx], s[idx]))
    return [np.array(o) for o in out]


def ladder_table(df, model_name, model_fn):
    y, g = df[LABEL].values, df[ID].values
    oofs = [oof_scores(df, f, model_fn) for _, f in LADDER]
    boots = subject_bootstrap(y, g, oofs)
    rows = []
    for k, (name, feats) in enumerate(LADDER):
        a = roc_auc_score(y, oofs[k])
        lo, hi = np.percentile(boots[k], [2.5, 97.5])
        row = {"model": model_name, "rung": name, "n_features": len(feats),
               "auc": round(a, 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3),
               "brier": round(brier_score_loss(y, oofs[k]), 4)}
        if k > 0:
            d = boots[k] - boots[k - 1]
            dl, dh = np.percentile(d, [2.5, 97.5])
            row.update({"delta_vs_prev": round(a - roc_auc_score(y, oofs[k - 1]), 3),
                        "delta_ci_low": round(dl, 3), "delta_ci_high": round(dh, 3),
                        "delta_significant": bool(dl > 0 or dh < 0)})
        rows.append(row)
    return pd.DataFrame(rows), oofs


def reliability_plot(df, out_png):
    y = df[LABEL].values
    final = LADDER[-1][1]
    raw = oof_scores(df, final, gbm)
    cal = oof_scores(df, final, gbm, calibrate=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect")
    for p, lab in ((raw, "raw"), (cal, "sigmoid-calibrated")):
        frac, mean = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(mean, frac, marker="o", label=f"{lab} (Brier {brier_score_loss(y, p):.3f})")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed conversion rate")
    ax.set_title("Reliability, final rung, out-of-fold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    return {"brier_raw": round(brier_score_loss(y, raw), 4), "brier_calibrated": round(brier_score_loss(y, cal), 4),
            "base_rate_brier": round(brier_score_loss(y, np.full(len(y), y.mean())), 4)}


def ladder_plot(res, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, (m, sub) in enumerate(res.groupby("model")):
        x = np.arange(len(sub)) + (i - 0.5) * 0.12
        ax.errorbar(x, sub["auc"], yerr=[sub["auc"] - sub["ci_low"], sub["ci_high"] - sub["auc"]],
                    marker="o", capsize=3, label=m)
    ax.set_xticks(range(len(LADDER)))
    ax.set_xticklabels([n for n, _ in LADDER], rotation=15, fontsize=8)
    ax.set_ylabel("OOF ROC-AUC (95% subject-bootstrap CI)")
    ax.set_title("Ablation ladder (ADNI train/val, grouped CV)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main(data_dir="../data", report_dir="../reports"):
    path = os.path.join(data_dir, "processed", "adni_train_val.csv")
    if not os.path.exists(path):
        sys.exit(f"{path} not found")
    os.makedirs(report_dir, exist_ok=True)
    cols = [ID, LABEL] + sorted({c for _, f in LADDER for c in f})
    df = pd.read_csv(path)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        sys.exit(f"Missing columns {missing}; edit the lists at the top of this file.")
    df = df.dropna(subset=[ID, LABEL]).reset_index(drop=True)
    print(f"{len(df)} pairs, {df[ID].nunique()} subjects, {int(df[LABEL].sum())} converting pairs, "
          f"{df.loc[df[LABEL] == 1, ID].nunique()} converting subjects")
    tabs = []
    for name, fn in (("LogReg", logreg), ("GBM", gbm)):
        t, _ = ladder_table(df, name, fn)
        tabs.append(t)
    res = pd.concat(tabs, ignore_index=True)
    res.to_csv(os.path.join(report_dir, "ablation_ladder.csv"), index=False)
    ladder_plot(res, os.path.join(report_dir, "ablation_ladder.png"))
    cal = reliability_plot(df, os.path.join(report_dir, "ablation_reliability.png"))
    pd.set_option("display.width", 220)
    print(res.to_string(index=False))
    print("Calibration (final rung, GBM):", cal)
    print("\nRead: a rung 'helps' only if delta_significant is True (paired CI excludes 0). Brier should beat "
          "base_rate_brier. Rung 4 depends on a follow-up visit; rung 3 is the honest prospective number.")


if __name__ == "__main__":
    main(*(sys.argv[1:3]))
