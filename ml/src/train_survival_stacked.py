"""
ml/src/train_survival_stacked.py   (E8)

E8 -- stage-conditioned survival ("stacked two-head model").

Question: does the cross-sectional stage head add anything to the prospective survival model, beyond
the seven baseline features the Cox model already sees?

Design (nested, dev only -- the frozen test set is NEVER read here):

  outer 5-fold, stratified by event, over the 1,704 dev subjects
    inner 3-fold, stratified by stage, to get OUT-OF-FOLD P(stage) for the outer-train subjects
    a stage model fitted on all outer-train subjects gives P(stage) for the outer-validation subjects
    Cox PH (ridge, alpha chosen on the same inner folds) is fitted twice:
        baseline : 7 baseline features
        stacked  : 7 baseline features + P(MCI) + P(AD)   (P(Normal) is the reference level)
    both are scored on the held-out outer fold

Two rules that make the comparison fair and non-optimistic:
  - a stacked model never sees a stage probability produced by a model that was trained on its own row;
  - both Cox models get the same inner folds and the same alpha grid.

Reported: per-fold C-index and time AUC (1/2/3 y), pooled out-of-fold C-index, and a subject-level
paired bootstrap of delta C-index (stacked - baseline) with a 95% CI and a two-sided p. A clean null
is a valid result: it would mean the stage head and the risk head are not redundant.

Run from ml/src:  python train_survival_stacked.py
Outputs:          ../reports/e8_stacked_cv.csv, e8_stacked_summary.json, e8_stacked_coefficients.csv
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from sksurv.linear_model import CoxPHSurvivalAnalysis
    from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc
    from sksurv.util import Surv
except ImportError:  # pragma: no cover
    sys.exit("scikit-survival is not installed. pip install scikit-survival (Python 3.11).")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_survival as ts  # noqa: E402  (reuse the exact survival table + feature list)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:  # pragma: no cover
    from sklearn.ensemble import HistGradientBoostingClassifier
    HAS_XGB = False

FEATURES = ts.FEATURES                      # 7 baseline features, identical to the shipped Cox model
STACKED = FEATURES + ["stage_p_mci", "stage_p_ad"]
ALPHAS = (0.01, 0.1, 1.0, 10.0)
N_OUTER, N_INNER = 5, 3
N_BOOT = 1000
STAGE_WEIGHTS = {0: 1.0, 1: 1.5, 2: 1.5}    # same custom weighting as the shipped stage model


# --------------------------------------------------------------------------- stage head
def stage_label_from_cdr(cdr: pd.Series) -> pd.Series:
    """CDR -> 3-class stage, exactly as the cross-sectional model builds it (0/0.5/>=1)."""
    return cdr.map(lambda c: 0 if c == 0 else (1 if c == 0.5 else 2)).astype(int)


def _stage_weights(y: np.ndarray) -> np.ndarray:
    return np.asarray([STAGE_WEIGHTS[int(c)] for c in y], dtype=float)


def stage_head():
    """Fixed hyperparameters on purpose: this experiment is about information, not tuning."""
    if HAS_XGB:
        return XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
            tree_method="hist", objective="multi:softprob", num_class=3,
            random_state=42, n_jobs=4, eval_metric="mlogloss",
        )
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=4, random_state=42)


def _fit_stage(X: pd.DataFrame, y: np.ndarray):
    m = stage_head()
    if HAS_XGB:
        m.fit(X, y, sample_weight=_stage_weights(y))
    else:
        m.fit(X, y)
    return m


def oof_stage_probs(X: pd.DataFrame, y: np.ndarray, n_splits: int = N_INNER, seed: int = 0) -> np.ndarray:
    """Out-of-fold P(stage) for every row: no row is ever scored by a model that saw it."""
    oof = np.full((len(X), 3), np.nan)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, va in skf.split(X, y):
        oof[va] = _fit_stage(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])
    if np.isnan(oof).any():
        raise RuntimeError("some rows never landed in a validation fold")
    return oof


# --------------------------------------------------------------------------- survival helpers
def surv_array(df: pd.DataFrame):
    return Surv.from_arrays(event=df["event"].astype(bool).values, time=df["time_years"].values)


def cindex(y, risk) -> float:
    return float(concordance_index_censored(y["event"], y["time"], risk)[0])


def fit_cox_select(X: pd.DataFrame, y, inner_splits, alphas=ALPHAS):
    """Pick alpha by mean inner C-index, then refit on all of X. Same grid for both arms."""
    best_alpha, best_score, best_model = None, -np.inf, None
    for a in alphas:
        scores = []
        for tr, va in inner_splits:
            m = make_pipeline(StandardScaler(), CoxPHSurvivalAnalysis(alpha=a))
            m.fit(X.iloc[tr], y[tr])
            scores.append(cindex(y[va], m.predict(X.iloc[va])))
        s = float(np.mean(scores))
        if s > best_score:
            best_alpha, best_score = a, s
    best_model = make_pipeline(StandardScaler(), CoxPHSurvivalAnalysis(alpha=best_alpha))
    best_model.fit(X, y)
    return best_model, best_alpha


def time_aucs(model, tr: pd.DataFrame, te: pd.DataFrame, risk: np.ndarray) -> dict:
    """Time-dependent AUC at each horizon, using the fold-train set for censoring weights only."""
    y_tr, y_te = surv_array(tr), surv_array(te)
    out = {f"auc_{int(h)}y": np.nan for h in ts.HORIZONS}
    times = np.array([h for h in ts.HORIZONS
                      if y_te["time"].min() < h < y_te["time"].max() and y_tr["time"].min() < h < y_tr["time"].max()])
    if not len(times):
        return out
    try:
        auc, _ = cumulative_dynamic_auc(y_tr, y_te, risk, times)
        for h, a in zip(times, np.atleast_1d(auc)):
            out[f"auc_{int(h)}y"] = float(a)
    except Exception as e:  # keep the run alive, never hide it
        print("  time-AUC warning:", e)
    return out


def paired_bootstrap_delta(y, risk_base: np.ndarray, risk_stacked: np.ndarray,
                           n: int = N_BOOT, seed: int = 0) -> dict:
    """Subject-level paired bootstrap of C(stacked) - C(baseline)."""
    rng = np.random.default_rng(seed)
    observed = cindex(y, risk_stacked) - cindex(y, risk_base)
    deltas = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y["event"][i].sum() < 2 or y["event"][i].sum() == len(i):
            continue
        deltas.append(cindex(y[i], risk_stacked[i]) - cindex(y[i], risk_base[i]))
    deltas = np.asarray(deltas)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p = float(min(1.0, 2 * min((deltas <= 0).mean(), (deltas >= 0).mean())))
    return {"delta_c": float(observed), "ci_low": float(lo), "ci_high": float(hi),
            "p_two_sided": p, "n_boot": int(len(deltas))}


# --------------------------------------------------------------------------- experiment
def run(data_dir="../data", report_dir="../reports", seed=42) -> dict:
    clean = pd.read_csv(os.path.join(data_dir, "interim", "adni_clean.csv"), low_memory=False)
    tab = ts.build_survival_table(clean).dropna(subset=FEATURES + ["event", "time_years"]).reset_index(drop=True)
    tab["split"] = ts.assign_split(tab, data_dir).values
    assert "test" in set(tab.split)
    dev = tab[tab.split == "dev"].reset_index(drop=True).copy()
    dev["stage"] = stage_label_from_cdr(dev["_baseline_CDR"])
    print(f"dev subjects: {len(dev)} | events: {int(dev.event.sum())} | "
          f"stage dist: {dev.stage.value_counts(normalize=True).sort_index().round(3).to_dict()}")
    print("The frozen test set is NOT read by this experiment.")

    y_all = surv_array(dev)
    outer = list(StratifiedKFold(N_OUTER, shuffle=True, random_state=seed).split(dev, dev["event"]))
    risk_base = np.full(len(dev), np.nan)
    risk_stacked = np.full(len(dev), np.nan)
    rows, alphas_used = [], []

    t0 = time.time()
    for k, (tr_i, va_i) in enumerate(outer):
        tr, va = dev.iloc[tr_i].reset_index(drop=True), dev.iloc[va_i].reset_index(drop=True)
        y_tr, y_va = surv_array(tr), surv_array(va)

        # stage probabilities: OOF inside the outer-train fold, full-fit for the outer-validation fold
        p_tr = oof_stage_probs(tr[FEATURES], tr["stage"].values, n_splits=N_INNER, seed=seed + k)
        p_va = _fit_stage(tr[FEATURES], tr["stage"].values).predict_proba(va[FEATURES])

        X_base_tr, X_base_va = tr[FEATURES], va[FEATURES]
        X_st_tr = tr[FEATURES].assign(stage_p_mci=p_tr[:, 1], stage_p_ad=p_tr[:, 2])
        X_st_va = va[FEATURES].assign(stage_p_mci=p_va[:, 1], stage_p_ad=p_va[:, 2])

        inner_folds = list(StratifiedKFold(N_INNER, shuffle=True, random_state=seed + k).split(tr, tr["event"]))
        m_base, a_base = fit_cox_select(X_base_tr, y_tr, inner_folds)
        m_st, a_st = fit_cox_select(X_st_tr, y_tr, inner_folds)

        rb, rs = m_base.predict(X_base_va), m_st.predict(X_st_va)
        risk_base[va_i], risk_stacked[va_i] = rb, rs
        for name, r in (("baseline (7 features)", rb), ("stacked (+ P stage)", rs)):
            row = {"fold": k, "model": name, "alpha": a_base if name.startswith("baseline") else a_st,
                   "c_index": cindex(y_va, r), "n_val": len(va), "n_events": int(va.event.sum())}
            row.update(time_aucs(m_base if name.startswith("baseline") else m_st, tr, va, r))
            rows.append(row)
        alphas_used.append({"fold": k, "alpha_baseline": a_base, "alpha_stacked": a_st})
        print(f"  fold {k}: C base {cindex(y_va, rb):.3f} | C stacked {cindex(y_va, rs):.3f}")

    cv = pd.DataFrame(rows)
    if np.isnan(risk_base).any() or np.isnan(risk_stacked).any():
        raise RuntimeError("some dev subjects were never in an outer validation fold")

    boot = paired_bootstrap_delta(y_all, risk_base, risk_stacked, seed=seed)
    pooled_base, pooled_st = cindex(y_all, risk_base), cindex(y_all, risk_stacked)
    summary = {
        "experiment": "E8 stage-conditioned survival (stacked two-head model)",
        "cohort": "ADNI dev subjects only; frozen test set not read",
        "n_subjects": int(len(dev)), "n_events": int(dev.event.sum()),
        "stage_dist": {int(k): float(v) for k, v in dev.stage.value_counts(normalize=True).items()},
        "cv_c_index_mean": {m: float(g["c_index"].mean()) for m, g in cv.groupby("model")},
        "cv_c_index_sd": {m: float(g["c_index"].std(ddof=1)) for m, g in cv.groupby("model")},
        "cv_auc_mean": {m: {c: float(g[c].mean()) for c in g.columns if c.startswith("auc_")}
                        for m, g in cv.groupby("model")},
        "pooled_c_index": {"baseline": float(pooled_base), "stacked": float(pooled_st)},
        "paired_bootstrap_delta_c": boot,
        "alphas": alphas_used,
        "stage_head": "XGBoost, fixed hyperparameters, custom weights 1/1.5/1.5",
        "rule": "improves only if the paired 95% CI for delta C-index excludes 0 and delta > 0",
        "runtime_seconds": round(time.time() - t0, 1),
    }

    os.makedirs(report_dir, exist_ok=True)
    cv.round(4).to_csv(os.path.join(report_dir, "e8_stacked_cv.csv"), index=False)
    json.dump(summary, open(os.path.join(report_dir, "e8_stacked_summary.json"), "w"), indent=2)

    # final coefficients on all dev, for the paper (HR per 1 SD; stage probabilities also per +0.1)
    inner_all = list(StratifiedKFold(N_INNER, shuffle=True, random_state=seed).split(dev, dev["event"]))
    p_dev = oof_stage_probs(dev[FEATURES], dev["stage"].values, n_splits=N_INNER, seed=seed)
    X_dev = dev[FEATURES].assign(stage_p_mci=p_dev[:, 1], stage_p_ad=p_dev[:, 2])
    m_full, a_full = fit_cox_select(X_dev, y_all, inner_all)
    cox, scaler = m_full[-1], m_full[0]
    coef = pd.DataFrame({
        "feature": STACKED,
        "coef_per_sd": cox.coef_,
        "hr_per_sd": np.exp(cox.coef_),
        "hr_per_0.1_raw": np.exp(cox.coef_ / scaler.scale_ * 0.1),
        "sd": scaler.scale_, "mean": scaler.mean_,
    })
    coef.round(4).to_csv(os.path.join(report_dir, "e8_stacked_coefficients.csv"), index=False)

    print("\n== pooled out-of-fold ==")
    print(f"  baseline C {pooled_base:.3f} | stacked C {pooled_st:.3f} | delta {boot['delta_c']:+.3f} "
          f"(95% CI {boot['ci_low']:+.3f} .. {boot['ci_high']:+.3f}, p={boot['p_two_sided']:.3f})")
    print("\n" + cv.groupby("model")[["c_index", "auc_1y", "auc_2y", "auc_3y"]].mean().round(3).to_string())
    print("\nCoefficients (all dev, alpha=%.2f):" % a_full)
    print(coef[["feature", "coef_per_sd", "hr_per_sd", "hr_per_0.1_raw"]].round(3).to_string(index=False))
    print(f"\nWrote {report_dir}/e8_stacked_cv.csv, e8_stacked_summary.json, e8_stacked_coefficients.csv")
    return summary


if __name__ == "__main__":
    run()
