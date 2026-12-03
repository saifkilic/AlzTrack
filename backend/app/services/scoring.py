"""
backend/app/services/scoring.py

Loads the ml/models artifacts and scores a visit:
  every visit      -> stage (Normal / MCI / Alzheimer's-consistent, with probabilities) + risk of CDR increase at 1/2/3 years
  from visit 2 on  -> progression since baseline: change per structure, speed relative to stable ADNI patients, fastest structure

Rules enforced here (see 01_PROJECT_STRUCTURE.md section 4):
  * feature engineering is IMPORTED from ml/src/features.py, never re-implemented
  * model feature names/order are checked against the loaded model and fail loudly (SchemaMismatchError)
  * ICV belongs to the patient: later visits reuse the baseline ICV (less noise in the progression numbers)
  * the two models use different volume scales (stage model: volume/ICV; survival model: volume/ICV * 1000, read from its schema)
  * out-of-range model-scale features are flagged; a far-out value (almost always a unit/scale bug) is an error

Provisional choices (change in one place): BORDERLINE_MARGIN, RISK_BAND, risk hidden for Alzheimer's-consistent stage.
"""
from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd


def _ensure_ml_src() -> None:
    src = os.environ.get("ML_SRC_PATH") or str(Path(__file__).resolve().parents[3] / "ml" / "src")
    if src not in sys.path:
        sys.path.insert(0, src)


_ensure_ml_src()
import features  # noqa: E402  (ml/src/features.py)
import labeling  # noqa: E402
from . import explain  # noqa: E402
import progression  # noqa: E402
import validation as ml_validation  # noqa: E402
from extraction import estimate_icv  # noqa: E402

HORIZONS = (1.0, 2.0, 3.0)
BORDERLINE_MARGIN = 0.15      # top-two probability gap below which a stage is flagged borderline (provisional)
RISK_BAND = 0.05              # risk is DISPLAYED to the nearest 5%: volume offsets move absolute risk more than ranking
ICV_MISMATCH_WARN = 0.10      # warn if a later visit supplies an ICV differing from the baseline ICV by more than this
CFG = features.ADNI_CONFIG


class SchemaMismatchError(RuntimeError):
    """Model feature names/order differ from what scoring.py builds."""


class InputValidationError(ValueError):
    def __init__(self, result):
        super().__init__("; ".join(result.errors))
        self.result = result


@dataclass
class VisitInput:
    hippocampus_mm3: float
    ventricles_mm3: float
    entorhinal_mm3: float
    mmse: float
    age: float
    sex: str
    education_years: float
    icv_mm3: Optional[float] = None            # measured / typed-in ICV
    mask_vol_mm3: Optional[float] = None       # FastSurfer MaskVol, used only when icv_mm3 is missing
    visit_date: Optional[date] = None
    volume_source: str = "manual"              # "fastsurfer" | "manual"
    clinical_cdr: Optional[float] = None       # stored record; used ONLY to decide whether to hide the risk, never as a model input


def _unwrap(obj, label: str):
    """Artifacts are sometimes saved as {'model': estimator, ...extras}. Returns (estimator, extras)."""
    if not isinstance(obj, dict):
        return obj, {}
    if "model" in obj:
        return obj["model"], {k: v for k, v in obj.items() if k != "model"}
    for k, v in obj.items():
        if hasattr(v, "predict_proba") or hasattr(v, "predict_survival_function"):
            return v, {kk: vv for kk, vv in obj.items() if kk != k}
    raise SchemaMismatchError(f"{label}: artifact is a dict without a model; keys are {sorted(obj)}")


def _schema_feature_names(schema: Optional[dict]):
    if isinstance(schema, dict):
        for k, v in schema.items():
            if ("feature" in k.lower() or "column" in k.lower()) and isinstance(v, list) and v and all(isinstance(x, str) for x in v):
                return v
    return None


def _model_feature_names(model, _depth: int = 0):
    if model is None or _depth > 4:
        return None
    for attr in ("feature_names_in_", "feature_name_"):
        v = getattr(model, attr, None)
        if v is not None and len(v):
            return [str(x) for x in v]
    if hasattr(model, "steps"):
        for _, step in reversed(model.steps):
            r = _model_feature_names(step, _depth + 1)
            if r:
                return r
    return None


def _volume_scale(schema: Optional[dict]) -> float:
    if schema and "volume_scale" in schema:
        return float(schema["volume_scale"])
    m = re.search(r"\*\s*([0-9.]+)", str((schema or {}).get("volume_scaling", "")))
    return float(m.group(1)) if m else 1.0


def _band(p: float) -> str:
    pct = p * 100
    if pct < 100 * RISK_BAND / 2:
        return f"under {int(RISK_BAND * 100)}%"
    if pct > 100 - 100 * RISK_BAND / 2:
        return f"over {int(100 - RISK_BAND * 100)}%"
    return f"about {int(round(pct / (RISK_BAND * 100)) * RISK_BAND * 100)}%"


def _survival_risk(model, X: pd.DataFrame, horizons=HORIZONS) -> list:
    """Probability of CDR increase within each horizon = 1 - S(t). Times are clipped to the domain the model was fitted on."""
    fn = list(model.predict_survival_function(X))[0]
    lo, hi = fn.domain
    return [float(1.0 - fn(np.clip(t, lo, hi))) for t in horizons]


class ScoringService:
    def __init__(self, cross_model, surv_model, cross_schema: Optional[dict] = None, surv_schema: Optional[dict] = None,
                 reference: Optional[dict] = None, icv_proxy_path: Optional[str] = None, versions: Optional[dict] = None,
                 age_min: float = 50, age_max: float = 104, fusion_model=None, fusion_schema: Optional[dict] = None,
                 interval_threshold: Optional[float] = None):
        cross_model, self.cross_extras = _unwrap(cross_model, "stage model")
        surv_model, self.surv_extras = _unwrap(surv_model, "survival model")
        self.cross_model, self.surv_model = cross_model, surv_model
        self.cross_schema, self.surv_schema = cross_schema or {}, surv_schema or {}
        # extra keys saved next to the model are NOT applied by this service: list them so nothing is ignored silently
        self.versions = dict(versions or {})
        for tag, ex in (("stage_artifact_extra_keys", self.cross_extras), ("survival_artifact_extra_keys", self.surv_extras)):
            if ex:
                self.versions[tag] = sorted(ex)
        self.reference, self.icv_proxy_path = reference, icv_proxy_path
        self.age_min, self.age_max = age_min, age_max
        self.surv_scale = _volume_scale(self.surv_schema)

        # Fusion v2 = retrospective classification of the baseline→follow-up interval.
        # Its label is "a CDR increase happened between these two visits", so it is offered as an
        # interval judgement, never as a forward forecast (see 02_...md 8.2).
        self.fusion_model = None
        self.fusion_cols: list[str] = []
        self.interval_threshold = None
        self.interval_threshold_source = None
        if fusion_model is not None:
            fusion_model, self.fusion_extras = _unwrap(fusion_model, "fusion model")
            schema = fusion_schema or {}
            cols = _schema_feature_names(schema) or _model_feature_names(fusion_model)
            if not cols:
                raise SchemaMismatchError("fusion model: no feature list in the model or its schema")
            self.fusion_model, self.fusion_schema, self.fusion_cols = fusion_model, schema, [str(c) for c in cols]
            thresholds = (schema or {}).get("thresholds") or {}
            if interval_threshold is not None:
                self.interval_threshold, self.interval_threshold_source = float(interval_threshold), "configured"
            elif thresholds.get("f1_tuned") is not None:
                self.interval_threshold = float(thresholds["f1_tuned"])
                self.interval_threshold_source = "f1_tuned (saved with the artifact)"
            else:
                self.interval_threshold, self.interval_threshold_source = 0.5, "default 0.5"

        # expected cross-sectional columns come from features.py itself, so training and inference cannot drift
        probe = pd.DataFrame([{"RID": 0, "stage_encoded": 0, "Hippocampus": 1.0, "Ventricles": 1.0, "Entorhinal": 1.0, "ICV": 1.0,
                               "MMSCORE": 28.0, "AGE": 70.0, "PTGENDER": "Male", "PTEDUCAT": 16.0}])
        probe = features.encode_gender_cross_sectional(features.normalize_volumes_cross_sectional(probe, CFG), CFG, verbose=False)
        self.cross_cols = features.assemble_cross_sectional_features(probe, CFG)[1]
        self._check("stage model", cross_model, {**self.cross_extras, **self.cross_schema}, self.cross_cols)
        classes = getattr(cross_model, "classes_", None)
        if classes is not None and list(classes) != list(range(len(labeling.STAGE_ORDER))):
            raise SchemaMismatchError(f"stage model classes_ {list(classes)} != {list(range(len(labeling.STAGE_ORDER)))}")

        # decision rule saved with the artifact: plain argmax, or the MCI-threshold override from notebook 10
        flags_in = {k: (self.cross_extras.get(k), self.cross_schema.get(k)) for k in ("use_mci_threshold", "mci_threshold")}
        for k, (a, b) in flags_in.items():
            if a is not None and b is not None and a != b:
                raise SchemaMismatchError(f"stage model: artifact and schema disagree on {k}: {a!r} vs {b!r}")
        pick = lambda k: flags_in[k][0] if flags_in[k][0] is not None else flags_in[k][1]
        self.use_thr = bool(pick("use_mci_threshold"))
        self.mci_thr = pick("mci_threshold")
        self.mci_class = int(self.cross_extras.get("mci_class", 1))
        if self.use_thr and self.mci_thr is None:
            raise SchemaMismatchError("stage model: use_mci_threshold is true but no mci_threshold was saved")
        self.decision_rule = f"MCI threshold {float(self.mci_thr):.2f}" if self.use_thr else "argmax"

        self.surv_cols = _model_feature_names(surv_model) or _schema_feature_names(self.surv_schema)
        if not self.surv_cols:
            raise SchemaMismatchError("survival model: no feature list in the model or its schema")
        self._check("survival model", surv_model, {**self.surv_extras, **self.surv_schema}, self.surv_cols)
        buildable = set(self._survival_dict(probe.iloc[0].to_dict(), 1.0))
        unknown = [c for c in self.surv_cols if c not in buildable]
        if unknown:
            raise SchemaMismatchError(f"survival model expects features scoring.py cannot build: {unknown}")

    @classmethod
    def from_dir(cls, models_dir: str, cross_model: str = "cross_sectional_adni_v3", surv_model: str = "survival_adni_v1",
                 reference: str = "progression_reference_v1", icv_proxy_path: Optional[str] = None, **kw):
        d = Path(models_dir)

        def schema(name):
            p = d / f"{name}_schema.json"
            return json.loads(p.read_text()) if p.exists() else {}

        ref_path = d / f"{reference}.json"
        ref = json.loads(ref_path.read_text()) if ref_path.exists() else None
        fusion_path = d / "fusion_adni_v2.joblib"
        fusion = joblib.load(fusion_path) if fusion_path.exists() else None
        versions = {"stage": cross_model, "survival": surv_model, "progression": reference if ref else None}
        if fusion is not None:
            versions["interval_fusion"] = "fusion_adni_v2"
        return cls(joblib.load(d / f"{cross_model}.joblib"), joblib.load(d / f"{surv_model}.joblib"), schema(cross_model),
                   schema(surv_model), ref, icv_proxy_path, versions,
                   fusion_model=fusion, fusion_schema=schema("fusion_adni_v2"), **kw)

    @staticmethod
    def _check(label, model, schema, expected):
        in_model = _model_feature_names(model)
        in_schema = _schema_feature_names(schema)
        for source, names in (("model", in_model), ("schema", in_schema)):
            if names is not None and list(names) != list(expected):
                raise SchemaMismatchError(f"{label}: {source} features {list(names)} != expected {list(expected)}")

    # ------------------------------------------------------------------ features
    def _survival_dict(self, row: dict, scale: float) -> dict:
        return {"Hippocampus_norm": row["Hippocampus_norm"] * scale, "Ventricles_norm": row["Ventricles_norm"] * scale,
                "Entorhinal_norm": row["Entorhinal_norm"] * scale, "MMSE": row["MMSCORE"], "AGE": row["AGE"],
                "sex": row["PTGENDER_encoded"], "EDUC": row["PTEDUCAT"]}

    def _stage_index(self, p) -> int:
        """Same rule as notebook 10's predict_with_class_threshold; plain argmax when no override was shipped."""
        if self.use_thr:
            if p[self.mci_class] >= float(self.mci_thr):
                return self.mci_class
            others = [c for c in range(len(p)) if c != self.mci_class]
            return int(others[int(np.argmax(p[others]))])
        return int(np.argmax(p))

    def _build(self, v: VisitInput, icv: float):
        sex = ml_validation.normalize_sex(v.sex)
        raw = pd.DataFrame([{"RID": 0, "stage_encoded": 0, "Hippocampus": v.hippocampus_mm3, "Ventricles": v.ventricles_mm3,
                             "Entorhinal": v.entorhinal_mm3, "ICV": icv, "MMSCORE": v.mmse, "AGE": v.age, "PTGENDER": sex,
                             "PTEDUCAT": v.education_years}])
        df = features.encode_gender_cross_sectional(features.normalize_volumes_cross_sectional(raw, CFG), CFG, verbose=False)
        Xc, cols = features.assemble_cross_sectional_features(df, CFG)
        if list(cols) != list(self.cross_cols):
            raise SchemaMismatchError(f"features.py now builds {cols}, scoring.py was set up for {self.cross_cols}")
        Xc = Xc[self.cross_cols].astype(float)
        Xs = pd.DataFrame([self._survival_dict(df.iloc[0].to_dict(), self.surv_scale)])[self.surv_cols].astype(float)
        return Xc, Xs

    def _interval_features(self, baseline: VisitInput, visit: VisitInput, icv: float) -> pd.DataFrame:
        """Fusion v2's 16 features: baseline state, change, rate and interval.

        Built with features.py's own normalisation so training and inference cannot drift.
        """
        if baseline.visit_date is None or visit.visit_date is None:
            raise InputValidationError(ml_validation.ValidationResult(
                errors=["visit_date is required on both visits to classify the interval"]))
        interval_years = (visit.visit_date - baseline.visit_date).days / 365.25
        if interval_years <= 0:
            raise InputValidationError(ml_validation.ValidationResult(
                errors=["the follow-up visit_date must be after the baseline visit_date"]))

        rows = pd.DataFrame([
            {"RID": 0, "stage_encoded": 0, "Hippocampus": baseline.hippocampus_mm3,
             "Ventricles": baseline.ventricles_mm3, "Entorhinal": baseline.entorhinal_mm3,
             "ICV": icv, "MMSCORE": baseline.mmse, "AGE": baseline.age, "PTGENDER": baseline.sex,
             "PTEDUCAT": baseline.education_years},
            {"RID": 0, "stage_encoded": 0, "Hippocampus": visit.hippocampus_mm3,
             "Ventricles": visit.ventricles_mm3, "Entorhinal": visit.entorhinal_mm3,
             "ICV": icv, "MMSCORE": visit.mmse, "AGE": visit.age, "PTGENDER": visit.sex,
             "PTEDUCAT": visit.education_years},
        ])
        norm = features.encode_gender_cross_sectional(
            features.normalize_volumes_cross_sectional(rows, CFG), CFG, verbose=False)
        base, current = norm.iloc[0], norm.iloc[1]
        data = {
            "baseline_Hippocampus_norm": base["Hippocampus_norm"],
            "baseline_Ventricles_norm": base["Ventricles_norm"],
            "baseline_Entorhinal_norm": base["Entorhinal_norm"],
            "baseline_MMSCORE": baseline.mmse,
            "Hippocampus_delta": current["Hippocampus_norm"] - base["Hippocampus_norm"],
            "Ventricles_delta": current["Ventricles_norm"] - base["Ventricles_norm"],
            "Entorhinal_delta": current["Entorhinal_norm"] - base["Entorhinal_norm"],
            "MMSE_delta": visit.mmse - baseline.mmse,
            "interval_years": interval_years,
            "Hippocampus_rate": (current["Hippocampus_norm"] - base["Hippocampus_norm"]) / interval_years,
            "Ventricles_rate": (current["Ventricles_norm"] - base["Ventricles_norm"]) / interval_years,
            "Entorhinal_rate": (current["Entorhinal_norm"] - base["Entorhinal_norm"]) / interval_years,
            "MMSE_rate": (visit.mmse - baseline.mmse) / interval_years,
            "baseline_AGE": baseline.age,
            "baseline_PTGENDER_encoded": base["PTGENDER_encoded"],
            "baseline_PTEDUCAT": baseline.education_years,
        }
        return pd.DataFrame([data])[list(self.fusion_cols)].astype(float)

    def _interval_progression(self, baseline: VisitInput, visit: VisitInput, icv: float) -> dict:
        """Fusion v2: did a CDR increase occur in the interval that just elapsed?"""
        if self.fusion_model is None:
            return {"available": False, "reason": "the fusion_adni_v2 artifact is not loaded"}
        X = self._interval_features(baseline, visit, icv)
        flags = []
        for r in ml_validation.check_feature_ranges(X.iloc[0].to_dict(), self.fusion_schema.get("training_ranges")):
            if r["severity"] == "error":
                raise SchemaMismatchError(f"fusion model: {r['feature']} = {r['value']:.6g} is far outside the training "
                                          f"range [{r['p1']:.6g}, {r['p99']:.6g}]: probable unit or scale bug")
            flags.append({"level": "warning", "code": "outside_fusion_training_range", "message":
                          f"{r['feature']} = {r['value']:.4g} is outside the fusion training range "
                          f"[{r['p1']:.4g}, {r['p99']:.4g}]"})
        probability = float(np.asarray(self.fusion_model.predict_proba(X))[0][1])
        above = probability >= float(self.interval_threshold)
        return {
            "available": True,
            "definition": ("probability that a CDR increase occurred between the baseline and this visit "
                           "(retrospective interval classification from fusion_adni_v2, not a forecast)"),
            "caveat": "the interval has already elapsed; use the 1/2/3-year risk for what happens next",
            "probability": probability,
            "percent": round(probability * 100, 1),
            "threshold": float(self.interval_threshold),
            "threshold_source": self.interval_threshold_source,
            "decision": "progression likely in this interval" if above else "no progression detected in this interval",
            "interval_years": float(X.iloc[0]["interval_years"]),
            "explanation": explain.fusion_contributions(self.fusion_model, X),
            "flags": flags,
        }

    def _resolve_icv(self, v: VisitInput):
        if v.icv_mm3 is not None:
            return float(v.icv_mm3), ("measured" if v.volume_source == "fastsurfer" else "manual"), None
        if v.mask_vol_mm3 is not None and self.icv_proxy_path:
            icv, flag = estimate_icv(v.mask_vol_mm3, self.icv_proxy_path)
            return float(icv), "estimated_from_scan", flag
        raise InputValidationError(ml_validation.ValidationResult(errors=["icv_mm3 is required (or mask_vol_mm3 with an ICV proxy configured)"]))

    # ------------------------------------------------------------------ main entry
    def analyze(self, visit: VisitInput, baseline: Optional[VisitInput] = None, previous: Optional[VisitInput] = None) -> dict:
        flags: list = []
        if baseline is not None:
            icv, src, pflag = self._resolve_icv(baseline)
            icv_source = "carried from the baseline visit" if src != "estimated_from_scan" else "estimated from the baseline scan (carried)"
            if visit.icv_mm3 is not None and abs(visit.icv_mm3 - icv) / icv > ICV_MISMATCH_WARN:
                flags.append({"level": "warning", "code": "icv_differs", "message":
                              f"ICV supplied for this visit ({visit.icv_mm3:,.0f}) differs from the baseline ICV ({icv:,.0f}) by more than "
                              f"{ICV_MISMATCH_WARN:.0%}; the baseline value is used for every visit"})
        else:
            icv, src, pflag = self._resolve_icv(visit)
            icv_source = src
        if src == "estimated_from_scan":
            flags.append({"level": "warning", "code": "icv_estimated", "message":
                          "ICV was estimated from the scan (typical error about 3%, up to about 9%); enter the true ICV if known"})
        if pflag:
            flags.append({"level": "warning", "code": "icv_extrapolated", "message": pflag})

        inputs = {"hippocampus_mm3": visit.hippocampus_mm3, "ventricles_mm3": visit.ventricles_mm3, "entorhinal_mm3": visit.entorhinal_mm3,
                  "icv_mm3": icv, "mmse": visit.mmse, "age": visit.age, "sex": visit.sex, "education_years": visit.education_years,
                  "volume_source": visit.volume_source}
        res = ml_validation.validate_visit_inputs(inputs, self.age_min, self.age_max)
        if not res.ok:
            raise InputValidationError(res)
        flags += [{"level": "warning", "code": "value_unusual", "message": w} for w in res.warnings]

        Xc, Xs = self._build(visit, icv)
        for model_name, X, schema in (("stage model", Xc, self.cross_schema), ("survival model", Xs, self.surv_schema)):
            for r in ml_validation.check_feature_ranges(X.iloc[0].to_dict(), schema.get("training_ranges")):
                if r["severity"] == "error":
                    raise SchemaMismatchError(f"{model_name}: {r['feature']} = {r['value']:.6g} is far outside the training range "
                                              f"[{r['p1']:.6g}, {r['p99']:.6g}]: probable unit or scale bug")
                flags.append({"level": "warning", "code": "outside_training_range", "message":
                              f"{r['feature']} = {r['value']:.4g} is outside the {model_name} training range [{r['p1']:.4g}, {r['p99']:.4g}]"})

        # stage
        p = np.asarray(self.cross_model.predict_proba(Xc))[0]
        order = [int(i) for i in np.argsort(p)[::-1]]
        label_idx = self._stage_index(p)
        second_idx = next(i for i in order if i != label_idx)
        stage = {"label": labeling.INT_TO_STAGE[label_idx], "decision_rule": self.decision_rule,
                 "probabilities": {labeling.INT_TO_STAGE[i]: float(p[i]) for i in range(len(p))},
                 "borderline": bool(p[order[0]] - p[order[1]] < BORDERLINE_MARGIN),
                 "second_choice": labeling.INT_TO_STAGE[second_idx]}
        if stage["borderline"]:
            flags.append({"level": "info", "code": "borderline_stage", "message":
                          f"Stage is borderline between {labeling.INT_TO_STAGE[order[0]]} and {labeling.INT_TO_STAGE[order[1]]}"})

        # risk
        advanced = stage["label"] == labeling.STAGE_ORDER[-1] or (visit.clinical_cdr is not None and visit.clinical_cdr >= 1)
        if baseline is None:
            # Proposal 5.5: the baseline visit reports a cross-sectional class only — with no prior
            # visit there is no interval and no conversion question yet.
            risk = {"available": False, "reason": "conversion risk needs a prior visit; this is the baseline visit"}
        elif advanced:
            risk = {"available": False, "reason": "not validated for established dementia (too few events in the test data)"}
        else:
            vals = _survival_risk(self.surv_model, Xs)
            risk = {"available": True, "definition": "chance of a CDR increase within the horizon (not a diagnosis of Alzheimer's disease)",
                    "horizons_years": list(HORIZONS), "probability": dict(zip(map(str, map(int, HORIZONS)), vals)),
                    "display": {str(int(h)): _band(v) for h, v in zip(HORIZONS, vals)}}

        baseline_Xs = self._build(baseline, icv)[1] if baseline is not None else None
        explanation = explain.explain_visit(self.cross_model, self.surv_model, Xc, Xs, baseline_Xs,
                                            labeling.INT_TO_STAGE)
        interval_progression = ({"available": False, "reason": "interval progression needs a prior visit"}
                               if baseline is None else self._interval_progression(baseline, visit, icv))
        flags += interval_progression.get("flags", [])
        out = {"model_versions": self.versions, "icv": {"mm3": icv, "source": icv_source}, "stage": stage, "risk": risk,
               "interval_progression": interval_progression,
               "progression": None, "progression_vs_previous": None, "flags": flags, "explanation": explanation,
               "features": {"stage_model": Xc.iloc[0].to_dict(), "survival_model": Xs.iloc[0].to_dict()}}
        if baseline is not None:
            out["progression"] = self._progress(baseline, visit, icv)
            if previous is not None and previous is not baseline:
                out["progression_vs_previous"] = self._progress(previous, visit, icv)
        return out

    def _progress(self, earlier: VisitInput, later: VisitInput, icv: float) -> dict:
        if earlier.visit_date is None or later.visit_date is None:
            raise InputValidationError(ml_validation.ValidationResult(errors=["visit_date is required on both visits to measure progression"]))
        years = (later.visit_date - earlier.visit_date).days / 365.25

        def norm(v):
            return {"Hippocampus": v.hippocampus_mm3 / icv, "Ventricles": v.ventricles_mm3 / icv,
                    "Entorhinal": v.entorhinal_mm3 / icv, "mmse": v.mmse}
        return progression.compare_visits(norm(earlier), norm(later), years, self.reference)
