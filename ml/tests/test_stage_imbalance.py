"""Tests for ml/src/stage_imbalance.py: path resolution, metric reporting and the paired bootstrap.
"""
import os
import numpy as np
import pandas as pd

import stage_imbalance as si


def _onehot(y, n_classes=3):
    p = np.full((len(y), n_classes), 0.001)
    p[np.arange(len(y)), y] = 0.997
    return p / p.sum(axis=1, keepdims=True)


def test_schema_follows_data_dir():
    name = "cross_sectional_adni_v3_schema.json"
    assert si.schema_path("../data") == os.path.join("..", "models", name)
    assert si.schema_path(os.path.join("cohort", "data")) == os.path.join("cohort", "models", name)


def test_metrics_reports_recall_per_class():
    y = np.array([0, 0, 1, 1, 2, 2])
    m = si.metrics(y, _onehot(y))
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0
    assert m["recall_ad"] == 1.0
    assert m["precision_ad"] == 1.0


def test_paired_delta_is_zero_for_identical_arms():
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame({"RID": np.repeat(np.arange(30), 10),
                       "stage_encoded": rng.integers(0, 3, n)})
    proba = _onehot(df["stage_encoded"].values)
    d = si.paired_delta_macro_f1(df, proba, proba, n=100, seed=0)
    assert abs(d["delta_macro_f1"]) < 1e-12
    assert d["ci_low"] <= 0 <= d["ci_high"]
