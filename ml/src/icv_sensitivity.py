"""
ml/src/icv_sensitivity.py   (how much does an error in ICV matter to the models?)

Your models take volumes divided by ICV (x1000). The FastSurfer pipeline gets ICV from a calibrated proxy that is off by
about 3% on average (worst 9.4% on 13 scans). This script re-scores the FINAL models on the held-out test rows after
deliberately corrupting ICV, and reports how much the results move. Nothing is retrained or tuned, so it does not touch
the test set in any way that changes the models.

If ICV is wrong by a factor (1 + e), every normalised volume is wrong by the factor 1/(1 + e):
  random error : e ~ Normal(0, sd) per patient, repeated 50 times   (sd = 3%, 5%, 9.4%)
  systematic   : the same e for everyone                              (-10%, -5%, +5%, +10%)

survival model   -> Harrell's C-index (own implementation: can differ from scikit-survival in the 3rd decimal; the
                    'none' row is the reference) + Spearman correlation of risk scores with the unperturbed ones
cross-sectional  -> accuracy, macro-F1, macro-AUC + % of patients whose predicted stage does not change

Usage (from ml/src, in .venv311):
  python icv_sensitivity.py survival
  python icv_sensitivity.py cross [model_name]        # default cross_sectional_adni_v3
  add the word  structures  to ALSO test a fixed offset (+-10%, +-20%) in one structure at a time, e.g.
  python icv_sensitivity.py survival structures
  python icv_sensitivity.py cross structures
Outputs: ../reports/icv_sensitivity_survival.csv, ../reports/icv_sensitivity_cross.csv
"""
from __future__ import annotations

import glob
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

NOISE_SD = [0.03, 0.05, 0.094]
BIAS = [-0.10, -0.05, 0.05, 0.10]
N_REP = 50
VOL_KEYS = ("hippo", "ventric", "entorh")
STRUCT_KEYS = {"Hippocampus": "hippo", "Ventricles": "ventric", "Entorhinal": "entorh"}
OFFSETS = [-0.20, -0.10, 0.10, 0.20]


def harrell_c(time, event, risk):
    time, event, risk = np.asarray(time, float), np.asarray(event, bool), np.asarray(risk, float)
    comparable = (time[:, None] < time[None, :]) & event[:, None]      # i had the event before j was lost/had it
    conc = (risk[:, None] > risk[None, :]) & comparable
    tie = (risk[:, None] == risk[None, :]) & comparable
    return float((conc.sum() + 0.5 * tie.sum()) / comparable.sum())


def perturb(df, cols, e):
    """ICV is off by a factor (1+e): every normalised volume becomes norm / (1+e)."""
    out = df.copy()
    f = 1.0 / (1.0 + np.clip(np.asarray(e, float), -0.9, None))
    for c in cols:
        out[c] = out[c].astype(float).values * f
    return out


def _spearman(a, b):
    return float(pd.Series(a).corr(pd.Series(b), method="spearman"))


def scenarios(evaluate, base_scores, df, cols, seed=0):
    """evaluate(df_perturbed) -> (dict of metrics, score_vector). Returns a tidy table."""
    rng = np.random.default_rng(seed)
    rows = [{"scenario": "none (reference)", "kind": "-", "size": 0.0, **evaluate(df)[0], "rank_corr_with_ref": 1.0}]
    for sd in NOISE_SD:
        reps = []
        for _ in range(N_REP):
            m, s = evaluate(perturb(df, cols, rng.normal(0, sd, len(df))))
            m["rank_corr_with_ref"] = _spearman(base_scores, s)
            reps.append(m)
        r = pd.DataFrame(reps)
        row = {"scenario": f"random error sd {sd:.1%}", "kind": "random", "size": sd}
        for c in r.columns:
            row[c] = r[c].mean()
            row[c + "_lo"], row[c + "_hi"] = r[c].quantile(0.025), r[c].quantile(0.975)
        rows.append(row)
    for b in BIAS:
        m, s = evaluate(perturb(df, cols, np.full(len(df), b)))
        m["rank_corr_with_ref"] = _spearman(base_scores, s)
        rows.append({"scenario": f"systematic {b:+.0%}", "kind": "bias", "size": b, **m})
    return pd.DataFrame(rows)


def structure_offsets(evaluate, base_scores, df, cols, offsets=OFFSETS):
    """Systematic offset in ONE structure at a time (e.g. FastSurfer's hippocampus 10% bigger than FreeSurfer's):
    multiplies that structure's normalised column by (1 + offset), leaves the others alone, and re-scores."""
    ref = evaluate(df)[0]
    rows = []
    for name, key in STRUCT_KEYS.items():
        col = [c for c in cols if key in c.lower()]
        if not col:
            continue
        for o in offsets:
            d = df.copy()
            d[col[0]] = d[col[0]].astype(float).values * (1.0 + o)
            m, sc = evaluate(d)
            row = {"structure": name, "offset": o, **m, "rank_corr_with_ref": _spearman(base_scores, sc)}
            for k in ("c_index", "accuracy", "macro_f1", "macro_auc"):
                if k in m:
                    row[f"delta_{k}"] = m[k] - ref[k]
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- survival model
def survival_sensitivity(table_csv="../reports/survival_table.csv", model_path="../models/survival_adni_v1.joblib",
                         report_dir="../reports", structures=False):
    from train_survival import FEATURES          # same feature list the model was trained with
    tab = pd.read_csv(table_csv)
    te = tab[tab["split"] == "test"].reset_index(drop=True)
    model = joblib.load(model_path)
    cols = [c for c in FEATURES if c.endswith("_norm")]
    print(f"test rows: {len(te)} ({int(te.event.sum())} events) | perturbed columns: {cols}")
    base = np.asarray(model.predict(te[FEATURES]))

    def evaluate(d):
        s = np.asarray(model.predict(d[FEATURES]))
        return {"c_index": harrell_c(d["time_years"], d["event"], s),
                "mean_risk_shift_in_sd": float((s.mean() - base.mean()) / base.std())}, s

    res = scenarios(evaluate, base, te, cols)
    ref = float(res.loc[0, "c_index"])
    res["delta_c_vs_ref"] = res["c_index"] - ref
    os.makedirs(report_dir, exist_ok=True)
    res.to_csv(os.path.join(report_dir, "icv_sensitivity_survival.csv"), index=False)
    show = res[["scenario", "c_index", "delta_c_vs_ref", "rank_corr_with_ref", "mean_risk_shift_in_sd"]].round(4)
    print(show.to_string(index=False))
    print(f"\nSelf-check: the reference C-index should be close to the test C-index you got from train_survival.py (0.781). Got {ref:.3f}.")
    if structures:
        st = structure_offsets(evaluate, base, te, cols)
        st.to_csv(os.path.join(report_dir, "structure_offsets_survival.csv"), index=False)
        print("\n== one structure at a time (offset applied to that structure only) ==")
        print(st[["structure", "offset", "c_index", "delta_c_index", "rank_corr_with_ref", "mean_risk_shift_in_sd"]].round(4).to_string(index=False))
    return res


# ----------------------------------------------------------------------------- cross-sectional model
def cross_sensitivity(model_name="cross_sectional_adni_v3", models_dir="../models", data_dir="../data",
                      report_dir="../reports", label_col="stage_encoded", structures=False):
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    import freeze_models as fm
    mp = os.path.join(models_dir, f"{model_name}.joblib")
    model = joblib.load(mp)
    model = model.get("model", model) if isinstance(model, dict) else model
    sp = os.path.join(models_dir, f"{model_name}_schema.json")
    feats = (fm._schema_features(json.load(open(sp))) if os.path.exists(sp) else None) or fm._model_features(model)
    if not feats:
        sys.exit("could not find the feature list in the schema or the model")
    cands = [p for p in glob.glob(os.path.join(data_dir, "processed", "*cross_sectional*test*.csv"))]
    if not cands:
        sys.exit(f"no *cross_sectional*test*.csv in {data_dir}/processed: pass the right folder")
    te = pd.read_csv(cands[0])
    te = te.dropna(subset=feats + [label_col]).reset_index(drop=True)
    cols = [c for c in feats if any(k in c.lower() for k in VOL_KEYS) and "norm" in c.lower()]
    if not cols:
        sys.exit(f"no normalised-volume columns found among the features: {feats}")
    print(f"test file: {os.path.basename(cands[0])} ({len(te)} rows) | perturbed columns: {cols}")
    y = te[label_col].values
    base_pred = model.predict(te[feats])
    base_scores = model.predict_proba(te[feats])[:, -1]

    def evaluate(d):
        p = model.predict_proba(d[feats])
        pred = p.argmax(axis=1)
        return {"accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"),
                "macro_auc": roc_auc_score(y, p, multi_class="ovr", average="macro"),
                "stage_unchanged": float((pred == np.asarray(base_pred)).mean())}, p[:, -1]

    res = scenarios(evaluate, base_scores, te, cols)
    for m in ("accuracy", "macro_f1", "macro_auc"):
        res[f"delta_{m}"] = res[m] - float(res.loc[0, m])
    os.makedirs(report_dir, exist_ok=True)
    res.to_csv(os.path.join(report_dir, "icv_sensitivity_cross.csv"), index=False)
    print(res[["scenario", "accuracy", "macro_f1", "macro_auc", "stage_unchanged", "delta_accuracy", "delta_macro_auc"]]
          .round(4).to_string(index=False))
    print("\nSelf-check: the reference row should match your notebook 10 test numbers (about 67.6% accuracy, 84.9% macro-AUC).")
    if structures:
        st = structure_offsets(evaluate, base_scores, te, cols)
        st.to_csv(os.path.join(report_dir, "structure_offsets_cross.csv"), index=False)
        print("\n== one structure at a time (offset applied to that structure only) ==")
        print(st[["structure", "offset", "accuracy", "macro_auc", "stage_unchanged", "delta_accuracy", "delta_macro_auc"]].round(4).to_string(index=False))
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] not in ("survival", "cross"):
        print(__doc__); sys.exit()
    flag = "structures" in a
    rest = [x for x in a[1:] if x != "structures"]
    if a[0] == "survival":
        survival_sensitivity(structures=flag)
    else:
        cross_sensitivity(*(rest[:1]), structures=flag)
