"""Per-visit explanations for the two shipped models.

Two exact, dependency-light attributions — no `shap` package, no sampling:

* Stage model (XGBoost): `pred_contribs=True` gives the exact TreeSHAP value of every feature
  for every class, in margin (log-odds) space. Contributions + bias = the class margin, which is
  what `predict_proba` turns into probabilities.
* Survival model (CoxPH on standardised features): the linear predictor is additive, so each
  feature contributes `coefficient x standardised value` in log-hazard space. Positive pushes the
  hazard up, negative pulls it down.

With a baseline visit, the difference between the two risk attributions is decomposed the same
way, which answers "why did this patient's risk move since last time".
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

FEATURE_LABELS = {
    "Hippocampus_norm": "Hippocampal volume (÷ ICV)",
    "Ventricles_norm": "Lateral ventricle volume (÷ ICV)",
    "Entorhinal_norm": "Entorhinal cortex volume (÷ ICV)",
    "MMSCORE": "MMSE score",
    "MMSE": "MMSE score",
    "AGE": "Age",
    "PTGENDER_encoded": "Sex",
    "sex": "Sex",
    "PTEDUCAT": "Education (years)",
    "EDUC": "Education (years)",
}

FUSION_LABELS = {
    "baseline_Hippocampus_norm": "Baseline hippocampal volume (÷ ICV)",
    "baseline_Ventricles_norm": "Baseline ventricle volume (÷ ICV)",
    "baseline_Entorhinal_norm": "Baseline entorhinal volume (÷ ICV)",
    "baseline_MMSCORE": "Baseline MMSE score",
    "Hippocampus_delta": "Hippocampal change since baseline",
    "Ventricles_delta": "Ventricle change since baseline",
    "Entorhinal_delta": "Entorhinal change since baseline",
    "MMSE_delta": "MMSE change since baseline",
    "interval_years": "Years between the two visits",
    "Hippocampus_rate": "Hippocampal change per year",
    "Ventricles_rate": "Ventricle change per year",
    "Entorhinal_rate": "Entorhinal change per year",
    "MMSE_rate": "MMSE change per year",
    "baseline_AGE": "Baseline age",
    "baseline_PTGENDER_encoded": "Sex",
    "baseline_PTEDUCAT": "Education (years)",
}

TOP_K = 5


def _row(frame: pd.DataFrame) -> pd.Series:
    return frame.iloc[0] if len(frame) else pd.Series(dtype=float)


def _top(contributions: dict[str, float], values: dict[str, float], k: int = TOP_K,
         positive: str = "increases", negative: str = "decreases",
         labels: Optional[dict[str, str]] = None) -> list[dict]:
    ranked = sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)[:k]
    return [{
        "feature": name,
        "label": (labels or FEATURE_LABELS).get(name, name),
        "value": float(values.get(name, float("nan"))),
        "contribution": float(value),
        "direction": positive if value > 0 else negative,
    } for name, value in ranked]


def stage_contributions(model, X: pd.DataFrame, class_names: dict[int, str]) -> dict[str, Any]:
    """Exact TreeSHAP for the XGBoost stage model, for the predicted class."""
    get_booster = getattr(model, "get_booster", None)
    if get_booster is None:
        return {"available": False, "reason": "the loaded stage model is not an XGBoost booster"}
    booster = get_booster()
    try:
        import xgboost as xgb
        contribs = booster.predict(xgb.DMatrix(X, feature_names=list(X.columns)), pred_contribs=True)
    except Exception as exc:                      # noqa: BLE001 - explanation must never fail a visit
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}

    n_features = X.shape[1] + 1
    if contribs.ndim != 3:
        return {"available": False, "reason": f"unexpected contribution shape {contribs.shape}"}
    if contribs.shape[2] == n_features:            # (rows, classes, features + bias)
        per_class = contribs[0, :, :-1]
        bias = contribs[0, :, -1]
    elif contribs.shape[1] == n_features:          # (rows, features + bias, classes)
        per_class = contribs[0, :-1, :].T
        bias = contribs[0, -1, :]
    else:
        return {"available": False, "reason": f"unexpected contribution shape {contribs.shape}"}

    probabilities = np.asarray(model.predict_proba(X))[0]
    predicted = int(np.argmax(probabilities))
    row = _row(X)
    values = {name: float(row[name]) for name in X.columns}
    contributions = {name: float(per_class[predicted, i]) for i, name in enumerate(X.columns)}
    margins = {class_names.get(i, str(i)): float(bias[i] + per_class[i].sum()) for i in range(per_class.shape[0])}
    return {
        "available": True,
        "method": "TreeSHAP (exact, xgboost pred_contribs)",
        "space": "log-odds margin; contributions + base_value = class margin",
        "predicted_class": class_names.get(predicted, str(predicted)),
        "predicted_probability": float(probabilities[predicted]),
        "base_value": float(bias[predicted]),
        "class_margins": margins,
        # sign is relative to the predicted class's score, not to disease severity
        "top": _top(contributions, values, positive="supports", negative="opposes"),
        "contributions": contributions,
    }


def risk_contributions(model, X: pd.DataFrame) -> dict[str, Any]:
    """Additive log-hazard attribution of the CoxPH model (standardised features)."""
    steps = getattr(model, "steps", None)
    estimator = steps[-1][1] if steps else model
    coefficients = getattr(estimator, "coef_", None)
    if coefficients is None:
        return {"available": False, "reason": "the loaded survival model is not a CoxPH model"}
    try:
        transformed = model[:-1].transform(X) if steps else np.asarray(X, dtype=float)
    except Exception as exc:                      # noqa: BLE001 - explanation must never fail a visit
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}

    transformed = np.asarray(transformed, dtype=float)[0]
    row = _row(X)
    values = {name: float(row[name]) for name in X.columns}
    contributions = {name: float(coefficients[i] * transformed[i]) for i, name in enumerate(X.columns)}
    log_hazard = float(sum(contributions.values()))
    return {
        "available": True,
        "method": "CoxPH linear predictor (contributions on standardised features)",
        "space": "log partial hazard; positive = higher risk",
        "log_hazard": log_hazard,
        "top": _top(contributions, values),
        "contributions": contributions,
    }


def longitudinal_change(current: dict[str, Any], baseline: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Decompose the change in log-hazard between the baseline and this visit, per feature."""
    if not current.get("available") or not baseline.get("available"):
        return None
    now, before = current["contributions"], baseline["contributions"]
    diffs = {name: now[name] - before[name] for name in now if name in before}
    delta = float(sum(diffs.values()))
    return {
        "method": "difference of the two CoxPH attributions (this visit − baseline)",
        "space": "change in log partial hazard",
        "log_hazard_change": delta,
        "direction": "increased" if delta > 0 else "decreased" if delta < 0 else "unchanged",
        "top": _top(diffs, {name: now[name] for name in diffs}),
    }


def fusion_contributions(model, X: pd.DataFrame) -> dict[str, Any]:
    """Exact TreeSHAP for the calibrated fusion model, averaged over its calibration folds.

    `CalibratedClassifierCV` wraps one fitted base estimator per fold. Each base estimator is a
    LightGBM model whose `pred_contrib` gives exact TreeSHAP in margin space; calibration is a
    monotone map on top, so the attribution ranks features the same way the score does. The
    payload states that, rather than implying contributions are in probability units.
    """
    folds = getattr(model, "calibrated_classifiers_", None)
    if not folds:
        return {"available": False, "reason": "the loaded fusion model is not a calibrated classifier"}
    parts, biases, values = [], [], {name: float(X.iloc[0][name]) for name in X.columns}
    for calibrated in folds:
        estimator = getattr(calibrated, "estimator", None)
        booster = getattr(estimator, "booster_", None)
        if booster is None:
            return {"available": False, "reason": "a fusion calibration fold has no LightGBM booster"}
        try:
            raw = np.asarray(booster.predict(X, pred_contrib=True))
        except Exception as exc:                  # noqa: BLE001 - explanation must never fail a visit
            return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}
        if raw.shape[1] != X.shape[1] + 1:
            return {"available": False, "reason": f"unexpected contribution shape {raw.shape}"}
        parts.append(raw[0, :-1])
        biases.append(float(raw[0, -1]))

    mean = np.mean(parts, axis=0)
    contributions = {name: float(mean[i]) for i, name in enumerate(X.columns)}
    return {
        "available": True,
        "method": "TreeSHAP (exact LightGBM pred_contrib, averaged over calibration folds)",
        "space": "log-odds of the underlying classifier; calibration is monotone on top",
        "base_value": float(np.mean(biases)),
        "margin": float(np.mean(biases) + mean.sum()),
        "top": _top(contributions, values, positive="supports progression in this interval",
                    negative="against progression in this interval", labels=FUSION_LABELS),
        "contributions": contributions,
    }


def explain_visit(cross_model, surv_model, Xc: pd.DataFrame, Xs: pd.DataFrame,
                  baseline_Xs: Optional[pd.DataFrame], class_names: dict[int, str]) -> dict[str, Any]:
    stage = stage_contributions(cross_model, Xc, class_names)
    risk = risk_contributions(surv_model, Xs)
    change = longitudinal_change(risk, risk_contributions(surv_model, baseline_Xs)) if baseline_Xs is not None else None
    return {"stage": stage, "risk": risk, "change": change,
            "visit_kind": "follow-up" if baseline_Xs is not None else "baseline"}
