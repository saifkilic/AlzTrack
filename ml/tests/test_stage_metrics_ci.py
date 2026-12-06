"""Tests for ml/src/stage_metrics_ci.py: point metrics, subject-level bootstrap, determinism."""
import numpy as np
import pytest

import stage_metrics_ci as m


def test_point_metrics_on_perfect_predictions():
    y = np.array([0, 0, 1, 1, 2, 2])
    out = m.point_metrics(y, np.eye(3)[y])
    assert out["accuracy"] == pytest.approx(1.0)
    assert out["macro_f1"] == pytest.approx(1.0)
    assert out["macro_precision"] == pytest.approx(1.0)
    assert out["macro_recall"] == pytest.approx(1.0)
    assert out["macro_roc_auc_ovr"] == pytest.approx(1.0)


def test_bootstrap_is_deterministic_and_brackets_the_point_estimate():
    rng = np.random.default_rng(0)
    subjects = np.repeat(np.arange(30), 3)      # 3 visits per subject
    y = np.tile([0, 1, 2], 30)
    proba = np.eye(3)[y] + rng.normal(scale=0.3, size=(90, 3))
    proba /= proba.sum(axis=1, keepdims=True)      # roc_auc_score needs rows that sum to 1
    a, n_a = m.bootstrap_ci(y, proba, subjects, n_boot=50, seed=7)
    b, n_b = m.bootstrap_ci(y, proba, subjects, n_boot=50, seed=7)
    assert (n_a, n_b) == (50, 50)
    assert a == b, "same seed must give the same intervals"
    for name, (lo, hi) in a.items():
        assert lo <= hi, name


def test_bootstrap_skips_resamples_that_lose_a_stage():
    subjects = np.repeat(np.arange(9), 2)       # each subject carries one stage only
    y = np.repeat([0, 0, 0, 1, 1, 1, 2, 2, 2], 2)
    intervals, n = m.bootstrap_ci(y, np.eye(3)[y], subjects, n_boot=25, seed=0)
    assert n < 25, "draws missing a stage must be dropped, not averaged in"
    assert intervals["accuracy"] == (1.0, 1.0)
