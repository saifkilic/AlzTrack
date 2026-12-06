"""Tests for ml/src/train_survival.py: the subject split and per-horizon estimability."""
import numpy as np
import pandas as pd
from sksurv.linear_model import CoxPHSurvivalAnalysis

import train_survival as ts


def _old_split(tmp_path, test_rids, dev_rids):
    proc = tmp_path / "processed"
    proc.mkdir()
    pd.DataFrame({"RID": test_rids}).to_csv(proc / "adni_test.csv", index=False)
    pd.DataFrame({"RID": dev_rids}).to_csv(proc / "adni_train_val.csv", index=False)
    return str(tmp_path)


def test_assign_split_keeps_old_roles_and_stratifies_unseen(tmp_path):
    root = _old_split(tmp_path, test_rids=[1, 2], dev_rids=[3, 4])
    # RID 1-4 are already decided; 5-8 are unseen stable, 9-12 unseen progressors
    tab = pd.DataFrame({"RID": list(range(1, 13)),
                        "event": [0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 1]})
    split = ts.assign_split(tab, root, test_frac=0.5, seed=42)
    roles = dict(zip(tab["RID"], split))
    assert (roles[1], roles[2], roles[3], roles[4]) == ("test", "test", "dev", "dev")

    unseen = tab["RID"] > 4
    unseen_test = tab[unseen][split[unseen] == "test"]
    assert unseen_test.groupby("event").size().to_dict() == {0: 2, 1: 2}, \
        "half of each event stratum, not half of the pooled unseen sample"
    # same seed, same split: the earlier random draw could not be reproduced
    assert ts.assign_split(tab, root, test_frac=0.5, seed=42).equals(split)


def _toy(n=60, span=1.0, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, len(ts.FEATURES))), columns=ts.FEATURES)
    df = X.copy()
    df["event"] = rng.random(n) < 0.5
    df["time_years"] = rng.random(n) * span + 0.05
    return df


def test_cv_summary_ignores_non_numeric_columns():
    cv = pd.DataFrame({"model": ["Cox", "Cox", "RSF"], "fold": [0, 1, 0],
                       "c_index": [0.70, 0.74, 0.71], "horizons_estimable": ["1|2|3", "1|2", "1"]})
    summ = ts.cv_summary(cv)
    assert ("c_index", "mean") in summ.columns
    assert summ.loc["Cox", ("c_index", "mean")] == 0.72
    assert "horizons_estimable" not in summ.columns.get_level_values(0)


def test_evaluate_names_the_horizons_it_could_not_estimate():
    tr, te = _toy(span=0.9, seed=1), _toy(span=0.9, seed=2)   # every follow-up is under 1 year
    model = CoxPHSurvivalAnalysis(alpha=1.0).fit(tr[ts.FEATURES], ts.surv_array(tr))
    res = ts.evaluate(model, tr, te, horizons=(1.0, 2.0, 3.0))
    assert np.isnan(res["auc_1y"]) and np.isnan(res["brier_skill_1y"])
    assert res["horizons_estimable"] == ""
    assert np.isfinite(res["c_index"])
