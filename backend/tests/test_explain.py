"""Tests for app/services/explain.py: exact stage attribution, CoxPH attribution, change decomposition."""
import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.services import explain

COLS = ["Hippocampus_norm", "Ventricles_norm", "Entorhinal_norm", "MMSCORE", "AGE", "PTGENDER_encoded", "PTEDUCAT"]
CLASSES = {0: "Normal", 1: "MCI", 2: "Alzheimer's-consistent"}


@pytest.fixture(scope="module")
def stage_model():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(120, len(COLS))), columns=COLS)
    y = rng.integers(0, 3, size=120)
    model = xgb.XGBClassifier(n_estimators=8, max_depth=2, num_class=3, objective="multi:softprob",
                              random_state=0, n_jobs=1)
    model.fit(X, y)
    return model


@pytest.fixture(scope="module")
def risk_model():
    scaler = StandardScaler().fit(np.random.default_rng(1).normal(size=(50, len(COLS))))

    class LinearCox:
        coef_ = np.array([-0.30, 0.16, -0.18, -0.55, 0.01, 0.09, -0.03])

    return Pipeline([("standardscaler", scaler), ("cox", LinearCox())])


def test_stage_contributions_sum_to_the_class_margin(stage_model):
    X = pd.DataFrame([[0.004, 0.03, 0.002, 27.0, 72.0, 1.0, 16.0]], columns=COLS)
    result = explain.stage_contributions(stage_model, X, CLASSES)

    assert result["available"] is True
    assert result["predicted_class"] in CLASSES.values()
    assert len(result["top"]) == explain.TOP_K
    assert set(result["contributions"]) == set(COLS)

    margins = stage_model.get_booster().predict(xgb.DMatrix(X, feature_names=COLS), output_margin=True)[0]
    predicted = int(np.argmax(stage_model.predict_proba(X)[0]))
    assert result["base_value"] + sum(result["contributions"].values()) == pytest.approx(margins[predicted], abs=1e-5)
    assert result["class_margins"][CLASSES[predicted]] == pytest.approx(margins[predicted], abs=1e-5)


def test_stage_contributions_degrade_gracefully_without_a_booster():
    model = RandomForestClassifier(n_estimators=2, random_state=0).fit(
        np.random.default_rng(2).normal(size=(20, len(COLS))), np.zeros(20))
    result = explain.stage_contributions(model, pd.DataFrame([[0.0] * len(COLS)], columns=COLS), CLASSES)
    assert result == {"available": False, "reason": "the loaded stage model is not an XGBoost booster"}


def test_risk_contributions_are_additive_in_log_hazard(risk_model):
    X = pd.DataFrame([[4.0, 30.0, 2.0, 27.0, 72.0, 1.0, 16.0]], columns=COLS)
    result = explain.risk_contributions(risk_model, X)

    assert result["available"] is True
    assert result["log_hazard"] == pytest.approx(sum(result["contributions"].values()))
    row = risk_model.steps[0][1].transform(X)[0]
    assert result["contributions"]["Hippocampus_norm"] == pytest.approx(risk_model.steps[-1][1].coef_[0] * row[0])
    assert len(result["top"]) == explain.TOP_K


def test_longitudinal_change_decomposes_the_difference():
    current = {"available": True, "contributions": {"Hippocampus_norm": -0.6, "MMSE": -0.2}}
    baseline = {"available": True, "contributions": {"Hippocampus_norm": -0.2, "MMSE": -0.1}}
    change = explain.longitudinal_change(current, baseline)

    assert change["log_hazard_change"] == pytest.approx(-0.5)
    assert change["direction"] == "decreased"
    assert change["top"][0]["feature"] == "Hippocampus_norm"
    assert change["top"][0]["contribution"] == pytest.approx(-0.4)


def test_longitudinal_change_is_absent_without_attributions():
    assert explain.longitudinal_change({"available": False}, {"available": False}) is None


def test_fusion_contributions_average_the_calibration_folds():
    import lightgbm as lgb
    from sklearn.calibration import CalibratedClassifierCV

    cols = list(explain.FUSION_LABELS)
    rng = np.random.default_rng(3)
    X = pd.DataFrame(rng.normal(size=(90, len(cols))), columns=cols)
    y = (X["Hippocampus_delta"] < 0).astype(int)
    base = lgb.LGBMClassifier(n_estimators=12, max_depth=2, verbose=-1, random_state=0)
    calibrated = CalibratedClassifierCV(base, method="sigmoid", cv=3).fit(X, y)

    result = explain.fusion_contributions(calibrated, X.iloc[[0]])
    assert result["available"] is True
    assert len(result["top"]) == explain.TOP_K
    assert set(result["contributions"]) == set(cols)
    assert result["margin"] == pytest.approx(result["base_value"] + sum(result["contributions"].values()))
    assert result["top"][0]["feature"] == "Hippocampus_delta"      # the signal the tiny model was trained on


def test_fusion_contributions_degrade_without_calibration_folds():
    result = explain.fusion_contributions(object(), pd.DataFrame([[0.0] * 16], columns=list(explain.FUSION_LABELS)))
    assert result == {"available": False, "reason": "the loaded fusion model is not a calibrated classifier"}


def test_explain_visit_marks_baseline_visits(stage_model, risk_model):
    X = pd.DataFrame([[0.004, 0.03, 0.002, 27.0, 72.0, 1.0, 16.0]], columns=COLS)
    baseline = explain.explain_visit(stage_model, risk_model, X, X, None, CLASSES)
    assert baseline["visit_kind"] == "baseline"
    assert baseline["change"] is None

    follow_up = explain.explain_visit(stage_model, risk_model, X, X, X, CLASSES)
    assert follow_up["visit_kind"] == "follow-up"
    assert follow_up["change"] is not None
