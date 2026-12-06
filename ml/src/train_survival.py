"""
ml/src/train_survival.py   (Week 1, step 4)

Prospective time-to-conversion model on ADNI. ONE ROW PER SUBJECT, features from the BASELINE visit only
(no follow-up information), so it answers the real clinical question: "how soon is this patient likely to
progress?" instead of "did progression already happen between two visits?".

Event      : first later visit whose CDGLOBAL is higher than the baseline CDGLOBAL
Time       : years from baseline to the event, or to the last visit with a CDGLOBAL (censored)
Features   : baseline normalised volumes, MMSE, age, sex, education.  CDR is NOT a feature (target leakage).
Models     : Cox PH (ridge)  |  Random Survival Forest  |  Gradient-boosted survival
Metrics    : C-index, time-dependent AUC at 1/2/3 y, Brier skill vs a Kaplan-Meier null.
Discipline : the subject partition honours the old frozen split (subjects in adni_test.csv stay in test,
             subjects in adni_train_val.csv stay in dev). The test set is scored ONCE (flag file guard).

Needs: scikit-survival  (pip install scikit-survival).  Use Python 3.11; wheels may be missing on 3.14.
Run from ml/src:  python train_survival.py cvonly   (debug/CV only, never touches the test set)
                  python train_survival.py          (full run; scores the test set ONCE). Add 'fast' for a smaller grid.
Outputs: ../reports/survival_*.csv, ../models/survival_adni_v1.joblib + survival_adni_v1_schema.json
"""
from __future__ import annotations

import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest
    from sksurv.linear_model import CoxPHSurvivalAnalysis
    from sksurv.metrics import brier_score, concordance_index_censored, cumulative_dynamic_auc
    from sksurv.nonparametric import kaplan_meier_estimator
    from sksurv.util import Surv
    HAS_SKSURV = True
except ImportError:
    HAS_SKSURV = False

# Column names in data/interim/adni_clean.csv (edit here if yours differ)
C_ID, C_DATE, C_CDR, C_MMSE = "RID", "EXAMDATE_x", "CDGLOBAL", "MMSCORE"
C_AGE, C_SEX, C_EDU, C_ICV = "AGE", "PTGENDER", "PTEDUCAT", "ICV"
VOLS = ["Hippocampus", "Ventricles", "Entorhinal"]
FEATURES = ["Hippocampus_norm", "Ventricles_norm", "Entorhinal_norm", "MMSE", "AGE", "sex", "EDUC"]
HORIZONS = (1.0, 2.0, 3.0)
OLD_PAIR_MODEL_BASELINE_ONLY_TEST_AUC = 0.661   # notebook 09, for reference only (different task)


# ----------------------------------------------------------------------------- data
def build_survival_table(clean: pd.DataFrame, min_gap_days: int = 30) -> pd.DataFrame:
    """One row per subject. Baseline = first visit with every baseline feature present."""
    d = clean.copy()
    d["_date"] = pd.to_datetime(d[C_DATE], errors="coerce")
    d = d.dropna(subset=["_date", C_ID]).sort_values([C_ID, "_date"])
    need = VOLS + [C_ICV, C_MMSE, C_AGE, C_SEX, C_EDU, C_CDR]
    rows = []
    for rid, g in d.groupby(C_ID):
        ok = g.dropna(subset=need)
        if ok.empty:
            continue
        b = ok.iloc[0]
        if b[C_CDR] >= 3:                       # cannot increase further
            continue
        fu = g[(g["_date"] >= b["_date"] + pd.Timedelta(days=min_gap_days)) & g[C_CDR].notna()]
        if fu.empty:
            continue
        up = fu[fu[C_CDR] > b[C_CDR]]
        if len(up):
            event, t = 1, (up.iloc[0]["_date"] - b["_date"]).days / 365.25
        else:
            event, t = 0, (fu.iloc[-1]["_date"] - b["_date"]).days / 365.25
        sex = b[C_SEX]
        if isinstance(sex, str):
            sex = 1 if sex.strip().lower().startswith("f") else 0
        row = {"RID": int(rid), "event": event, "time_years": t, "baseline_date": b["_date"],
               "MMSE": b[C_MMSE], "AGE": b[C_AGE], "sex": sex, "EDUC": b[C_EDU],
               "n_followups": len(fu), "_baseline_CDR": b[C_CDR]}   # _baseline_CDR: audit only, never a feature
        for v in VOLS:
            row[f"{v}_norm"] = b[v] / b[C_ICV] * 1000.0
        rows.append(row)
    return pd.DataFrame(rows)


def assign_split(tab: pd.DataFrame, data_dir: str, test_frac=0.2, seed=42) -> pd.Series:
    """Subjects in the old frozen test set stay in test; old train/val stay in dev.

    Unseen subjects (in practice all of ADNI2/ADNIGO, which the old pair split never contained) are
    assigned by a seeded draw stratified on event status, so progressors and non-progressors each keep
    `test_frac` in test and the split reproduces exactly. The earlier unstratified draw left the test
    event rate to chance (154/446 = 34.5% against 36.2% overall). One row per subject, so the split is
    group-aware by construction.
    """
    proc = os.path.join(data_dir, "processed")
    old_te, old_dev = set(), set()
    try:
        old_te = set(pd.read_csv(os.path.join(proc, "adni_test.csv"), usecols=["RID"])["RID"].astype(int))
        old_dev = set(pd.read_csv(os.path.join(proc, "adni_train_val.csv"), usecols=["RID"])["RID"].astype(int))
    except (FileNotFoundError, ValueError):
        print("Old split files not found: using a fresh stratified subject split.")
    split = pd.Series("dev", index=tab.index)
    unseen = []
    for i, rid in tab["RID"].items():
        if rid in old_te:
            split[i] = "test"
        elif rid in old_dev:
            split[i] = "dev"
        else:
            unseen.append(i)
    if unseen:
        rng = np.random.default_rng(seed)
        for _, grp in tab.loc[unseen].groupby("event"):      # sorted keys: reproducible
            idx = list(grp.index)
            order = rng.permutation(len(idx))
            n_test = int(round(test_frac * len(idx)))
            split.loc[[idx[k] for k in order[:n_test]]] = "test"
        print(f"Unseen subjects: {len(unseen)} (event-stratified {test_frac:.0%} test draw, seed {seed}).")
    overlap = set(tab.loc[split == "dev", "RID"]) & set(tab.loc[split == "test", "RID"])
    assert not overlap, "subject leakage between dev and test"
    return split


# ----------------------------------------------------------------------------- models
def model_zoo(fast=False):
    zoo = {
        "CoxPH (ridge)": (make_pipeline(StandardScaler(), CoxPHSurvivalAnalysis()),
                          {"coxphsurvivalanalysis__alpha": [0.01, 0.1, 1.0, 10.0]}),
        "RandomSurvivalForest": (RandomSurvivalForest(n_estimators=150 if fast else 300, n_jobs=-1, random_state=0),
                                 {"min_samples_leaf": [15, 40] if fast else [10, 25, 50],
                                  "max_features": ["sqrt"] if fast else ["sqrt", None]}),
        "GradientBoostingSurvival": (GradientBoostingSurvivalAnalysis(random_state=0, subsample=0.8),
                                     {"learning_rate": [0.05], "n_estimators": [100] if fast else [100, 300],
                                      "max_depth": [2, 3]}),
    }
    return zoo


def surv_array(df):
    return Surv.from_arrays(event=df["event"].astype(bool).values, time=df["time_years"].values)


def survival_probs(model, X, times):
    out = []
    for fn in model.predict_survival_function(X):
        lo, hi = fn.domain
        out.append([float(fn(np.clip(t, lo, hi))) for t in times])
    return np.asarray(out)


def km_null(y_tr, n, times):
    t, s = kaplan_meier_estimator(y_tr["event"], y_tr["time"])
    vals = [s[max(np.searchsorted(t, tt, side="right") - 1, 0)] for tt in times]
    return np.tile(vals, (n, 1))


def evaluate(model, tr, te, horizons=HORIZONS):
    """Metrics of a fitted model on `te`, using `tr` only for censoring weights / the KM null.

    Each horizon is scored on its own: a horizon the censoring distribution cannot support is left NaN
    and named in `horizons_estimable`, instead of taking every other horizon down with it. The earlier
    batched call let one unsupported horizon raise inside `cumulative_dynamic_auc` and blanked AUC and
    Brier skill at all three horizons for that fold.
    """
    y_tr, y_te = surv_array(tr), surv_array(te)
    X_te = te[FEATURES]
    risk = model.predict(X_te)
    res = {"c_index": concordance_index_censored(y_te["event"], y_te["time"], risk)[0]}
    for h in horizons:
        res[f"auc_{int(h)}y"] = np.nan
        res[f"brier_skill_{int(h)}y"] = np.nan
    estimable = []
    for h in horizons:
        # a horizon is estimable only when the fit and the evaluation follow-up both straddle it
        if not (y_tr["time"].min() < h < y_tr["time"].max()
                and y_te["time"].min() < h < y_te["time"].max()):
            continue
        try:
            auc, _ = cumulative_dynamic_auc(y_tr, y_te, risk, [h])
            _, b = brier_score(y_tr, y_te, survival_probs(model, X_te, [h]), [h])
            _, b0 = brier_score(y_tr, y_te, km_null(y_tr, len(te), [h]), [h])
            res[f"auc_{int(h)}y"] = float(np.atleast_1d(auc)[0])
            res[f"brier_skill_{int(h)}y"] = float(1 - np.atleast_1d(b)[0] / np.atleast_1d(b0)[0])
            estimable.append(int(h))
        except Exception as e:                           # keep the run alive, name the horizon
            print(f"  metric warning at {int(h)}y:", e)
    res["horizons_estimable"] = "|".join(str(h) for h in estimable)
    return res


def cv_compare(dev, fast=False, seed=42):
    zoo = model_zoo(fast)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(dev, dev["event"]))
    rows = []
    for name, (est, grid) in zoo.items():
        for k, (tr_i, va_i) in enumerate(folds):
            tr, va = dev.iloc[tr_i], dev.iloc[va_i]
            inner = list(StratifiedKFold(3, shuffle=True, random_state=k).split(tr, tr["event"]))
            gs = GridSearchCV(est, grid, cv=inner, n_jobs=1, refit=True)
            gs.fit(tr[FEATURES], surv_array(tr))
            r = evaluate(gs.best_estimator_, tr, va)
            r.update({"model": name, "fold": k})
            rows.append(r)
            print(f"  {name:26s} fold {k}: C={r['c_index']:.3f}")
    return pd.DataFrame(rows)


def cv_summary(cv: pd.DataFrame) -> pd.DataFrame:
    """Mean/std of the numeric fold metrics per model. Non-numeric columns (horizons_estimable) are
    excluded rather than aggregated, which would raise."""
    numeric = cv.select_dtypes(include="number").assign(model=cv["model"])
    return numeric.groupby("model").agg(["mean", "std"]).drop(columns="fold", level=0).round(3)


def bootstrap_cindex(model, te, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    y, risk = surv_array(te), model.predict(te[FEATURES])
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(te), len(te))
        if y["event"][i].sum() < 2:
            continue
        vals.append(concordance_index_censored(y["event"][i], y["time"][i], risk[i])[0])
    return np.percentile(vals, [2.5, 97.5])


def predict_risk(model, X: pd.DataFrame, horizons=HORIZONS) -> pd.DataFrame:
    """Probability of conversion within each horizon = 1 - S(t). This is what the app should call."""
    p = 1.0 - survival_probs(model, X[FEATURES], horizons)
    return pd.DataFrame(p, columns=[f"risk_{int(h)}y" for h in horizons], index=X.index)


# ----------------------------------------------------------------------------- main
def main(data_dir="../data", report_dir="../reports", model_dir="../models", fast=False, rescore=False, cv_only=False):
    if not HAS_SKSURV:
        sys.exit("scikit-survival is not installed. pip install scikit-survival (Python 3.11 recommended).")
    for p in (report_dir, model_dir):
        os.makedirs(p, exist_ok=True)
    clean = pd.read_csv(os.path.join(data_dir, "interim", "adni_clean.csv"), low_memory=False)
    tab = build_survival_table(clean).dropna(subset=FEATURES + ["event", "time_years"]).reset_index(drop=True)
    tab["split"] = assign_split(tab, data_dir).values
    dev, test = tab[tab.split == "dev"].reset_index(drop=True), tab[tab.split == "test"].reset_index(drop=True)
    print(f"Subjects: {len(tab)} | dev {len(dev)} ({int(dev.event.sum())} events) | test {len(test)} "
          f"({int(test.event.sum())} events) | median follow-up {tab.time_years.median():.1f} y")
    tab.drop(columns=["_baseline_CDR"]).to_csv(os.path.join(report_dir, "survival_table.csv"), index=False)

    print("\n== 5-fold CV on dev (nested grid search) ==")
    cv = cv_compare(dev, fast)
    cv.to_csv(os.path.join(report_dir, "survival_cv_folds.csv"), index=False)
    summ = cv_summary(cv)
    summ.to_csv(os.path.join(report_dir, "survival_cv_summary.csv"))
    print(summ.to_string())

    if cv_only:
        print("\ncv_only=True: stopped before the test set. Test NOT scored.")
        return
    # model choice: highest CV C-index, but prefer the simpler model if within 0.005
    means = cv.groupby("model")["c_index"].mean()
    best = means.idxmax()
    if means["CoxPH (ridge)"] >= means[best] - 0.005:
        best = "CoxPH (ridge)"
    print(f"\nChosen on CV only: {best}")

    flag = os.path.join(report_dir, "survival_test_scored.flag")
    if os.path.exists(flag) and not rescore:
        sys.exit("Test set already scored once. Re-run with rescore=True only if you accept that it is no "
                 "longer a clean test (and say so in the report).")
    zoo = model_zoo(fast)
    final = {}
    for name in {best, "CoxPH (ridge)"}:
        est, grid = zoo[name]
        gs = GridSearchCV(est, grid, cv=list(StratifiedKFold(5, shuffle=True, random_state=42)
                                             .split(dev, dev["event"])), refit=True)
        gs.fit(dev[FEATURES], surv_array(dev))
        final[name] = gs.best_estimator_
    out = []
    for name, m in final.items():
        r = evaluate(m, dev, test)
        lo, hi = bootstrap_cindex(m, test)
        r.update({"model": name, "c_index_ci_low": lo, "c_index_ci_high": hi,
                  "role": "chosen" if name == best else "reference"})
        out.append(r)
    test_res = pd.DataFrame(out).round(3)
    test_res.to_csv(os.path.join(report_dir, "survival_test_results.csv"), index=False)
    open(flag, "w").write("test set scored once\n")
    print("\n== FROZEN TEST (scored once) ==")
    print(test_res.to_string(index=False))
    print(f"\nReference: baseline-only pair model, test ROC-AUC {OLD_PAIR_MODEL_BASELINE_ONLY_TEST_AUC} "
          "(different task and horizon; compare qualitatively, not as a leaderboard).")

    # final artifact: refit chosen model on ALL subjects (dev+test) is NOT done: keep the dev-fit model so
    # the reported test numbers describe exactly the shipped artifact.
    joblib.dump(final[best], os.path.join(model_dir, "survival_adni_v1.joblib"))
    ranges = {f: {"min": float(tab[f].min()), "p1": float(tab[f].quantile(.01)),
                  "p99": float(tab[f].quantile(.99)), "max": float(tab[f].max())} for f in FEATURES}
    json.dump({"model": best, "features": FEATURES, "horizons_years": list(HORIZONS),
               "output": "risk_{h}y = 1 - S(h) = probability of CDR increase within h years of the visit",
               "volume_scaling": "volume / ICV * 1000", "excluded": ["CDR (target leakage)"],
               "training_ranges": ranges},
              open(os.path.join(model_dir, "survival_adni_v1_schema.json"), "w"), indent=2)
    print("Saved models/survival_adni_v1.joblib (+ schema).")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(fast="fast" in a, rescore="rescore" in a, cv_only="cvonly" in a)
