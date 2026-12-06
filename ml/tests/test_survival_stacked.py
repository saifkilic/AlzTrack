"""Tests for ml/src/train_survival_stacked.py (E8): stage labels, OOF stacking, Cox selection, bootstrap."""
import numpy as np
import pandas as pd
import pytest

from sksurv.util import Surv

import train_survival_stacked as e8


def test_stage_label_from_cdr_maps_the_three_bands():
    cdr = pd.Series([0.0, 0.5, 1.0, 2.0, 3.0])
    assert e8.stage_label_from_cdr(cdr).tolist() == [0, 1, 2, 2, 2]


def test_oof_stage_probs_are_normalised_and_learn_something():
    rng = np.random.default_rng(0)
    n = 300
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    # a learnable 3-class rule, balanced enough for 3 stratified folds
    y = np.digitize(X["a"].values, [-0.6, 0.6]).astype(int)
    proba = e8.oof_stage_probs(X, y, n_splits=3, seed=0)
    assert proba.shape == (n, 3)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert (proba >= 0).all()
    # out-of-fold predictions on a learnable rule must beat chance (0.33) comfortably
    assert (proba.argmax(axis=1) == y).mean() > 0.7


def test_paired_bootstrap_delta_is_zero_for_identical_risks():
    rng = np.random.default_rng(1)
    n = 200
    y = Surv.from_arrays(event=rng.random(n) < 0.4, time=rng.random(n) * 5 + 0.1)
    risk = rng.normal(size=n)
    d = e8.paired_bootstrap_delta(y, risk, risk, n=200, seed=0)
    assert d["delta_c"] == pytest.approx(0.0, abs=1e-12)
    assert d["ci_low"] <= 0 <= d["ci_high"]
    assert d["p_two_sided"] > 0.5


def test_fit_cox_select_returns_a_model_from_the_grid():
    rng = np.random.default_rng(2)
    n = 160
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["x1", "x2", "x3"])
    y = Surv.from_arrays(event=rng.random(n) < 0.5, time=rng.random(n) * 4 + 0.2)
    splits = [(np.arange(0, 120), np.arange(120, 160))]
    model, alpha = e8.fit_cox_select(X, y, splits, alphas=(0.1, 10.0))
    assert alpha in (0.1, 10.0)
    assert model.predict(X).shape == (n,)
