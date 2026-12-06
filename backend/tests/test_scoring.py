"""Uses small stand-in models (the real artifacts need your data). What is tested is the plumbing:
schema checks, volume scales, ICV rule, stage/risk output, progression, validation errors."""
from datetime import date

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from app.services import scoring as sc
import progression as pg

CROSS_COLS = ["Hippocampus_norm", "Ventricles_norm", "Entorhinal_norm", "MMSCORE", "AGE", "PTGENDER_encoded", "PTEDUCAT"]
SURV_COLS = ["Hippocampus_norm", "Ventricles_norm", "Entorhinal_norm", "MMSE", "AGE", "sex", "EDUC"]


class StubStage:
    """Predicts a fixed probability vector; carries the feature names a real sklearn/xgboost model would."""
    def __init__(self, probs=(0.2, 0.6, 0.2), cols=CROSS_COLS):
        self.probs, self.feature_names_in_, self.classes_ = np.array(probs), np.array(cols), np.array([0, 1, 2])
        self.last_X = None

    def predict_proba(self, X):
        self.last_X = X.copy()
        return np.tile(self.probs, (len(X), 1))


class _Fn:
    domain = (0.1, 10.0)

    def __init__(self, h):
        self.h = h

    def __call__(self, t):
        return float(np.exp(-self.h * t))


class StubSurv:
    def __init__(self, h=0.08, cols=SURV_COLS):
        self.h, self.feature_names_in_ = h, np.array(cols)
        self.last_X = None

    def predict_survival_function(self, X):
        self.last_X = X.copy()
        return [_Fn(self.h) for _ in range(len(X))]


RANGES_CROSS = {"Hippocampus_norm": {"min": 0.0025, "p1": 0.0030, "p99": 0.0060, "max": 0.0080},
                "Ventricles_norm": {"min": 0.003, "p1": 0.006, "p99": 0.075, "max": 0.10},
                "Entorhinal_norm": {"min": 0.0008, "p1": 0.0010, "p99": 0.0036, "max": 0.0050}}
RANGES_SURV = {k: {kk: vv * 1000 for kk, vv in r.items()} for k, r in RANGES_CROSS.items()}


def reference(tmp_path):
    rng = np.random.default_rng(0)
    base = {"Hippocampus": 0.0045, "Ventricles": 0.02, "Entorhinal": 0.0019}
    rows = []
    for i in range(400):
        label, iv = int(rng.random() < 0.3), rng.uniform(0.5, 3.0)
        row = {"RID": i // 2, "label": label, "interval_years": iv, "MMSE_delta": rng.normal(-0.3 - 1.2 * label, 1.0) * iv}
        for st, sign in pg.STRUCTURES.items():
            row[f"baseline_{st}_norm"] = base[st]
            row[f"{st}_delta"] = sign * rng.normal(0.8 + 2.0 * label, 0.8) / 100 * iv * base[st]
        rows.append(row)
    pd.DataFrame(rows).to_csv(tmp_path / "p.csv", index=False)
    return pg.build_reference(str(tmp_path / "p.csv"))


def service(tmp_path, stage=None, surv=None, **kw):
    ref = kw.pop("reference", reference(tmp_path))
    return sc.ScoringService(stage or StubStage(), surv or StubSurv(), {"training_ranges": RANGES_CROSS},
                             {"volume_scaling": "volume / ICV * 1000", "training_ranges": RANGES_SURV}, ref, **kw)


def visit(**kw):
    base = dict(hippocampus_mm3=6500, ventricles_mm3=40000, entorhinal_mm3=2600, mmse=27, age=74, sex="Female", education_years=16,
                icv_mm3=1_450_000, visit_date=date(2024, 1, 10), volume_source="manual")
    base.update(kw)
    return sc.VisitInput(**base)


FUSION_COLS = ["baseline_Hippocampus_norm", "baseline_Ventricles_norm", "baseline_Entorhinal_norm",
               "baseline_MMSCORE", "Hippocampus_delta", "Ventricles_delta", "Entorhinal_delta",
               "MMSE_delta", "interval_years", "Hippocampus_rate", "Ventricles_rate",
               "Entorhinal_rate", "MMSE_rate", "baseline_AGE", "baseline_PTGENDER_encoded",
               "baseline_PTEDUCAT"]


class StubFusion:
    def __init__(self, p=0.4):
        self.p, self.seen = p, None

    def predict_proba(self, X):
        self.seen = X.copy()
        return np.tile([1 - self.p, self.p], (len(X), 1))


def test_baseline_visit_reports_stage_only(tmp_path):
    """Proposal 5.5: the first visit is a cross-sectional class, not a conversion percentage."""
    out = service(tmp_path).analyze(visit())
    assert out["stage"]["label"] == "MCI" and sum(out["stage"]["probabilities"].values()) == pytest.approx(1.0)
    assert out["risk"]["available"] is False and "needs a prior visit" in out["risk"]["reason"]
    assert out["interval_progression"]["available"] is False
    assert "prior visit" in out["interval_progression"]["reason"]
    assert out["progression"] is None
    assert out["explanation"]["visit_kind"] == "baseline"


def test_volume_scales_differ_between_the_two_models(tmp_path):
    stage, surv = StubStage(), StubSurv()
    base = visit(hippocampus_mm3=6500, icv_mm3=1_450_000)
    service(tmp_path, stage, surv).analyze(visit(hippocampus_mm3=6500, icv_mm3=1_450_000,
                                                 visit_date=date(2025, 1, 10)), baseline=base)
    h = 6500 / 1_450_000
    assert stage.last_X["Hippocampus_norm"].iloc[0] == pytest.approx(h)               # features.py: vol / ICV
    assert surv.last_X["Hippocampus_norm"].iloc[0] == pytest.approx(h * 1000)         # survival schema: vol / ICV * 1000
    assert list(stage.last_X.columns) == CROSS_COLS and list(surv.last_X.columns) == SURV_COLS


def test_sex_encoding_matches_features_py(tmp_path):
    stage = StubStage()
    s = service(tmp_path, stage)
    s.analyze(visit(sex="Male")); male = stage.last_X["PTGENDER_encoded"].iloc[0]
    s.analyze(visit(sex="Female")); female = stage.last_X["PTGENDER_encoded"].iloc[0]
    assert (male, female) == (0, 1)


def test_schema_mismatch_fails_loudly(tmp_path):
    with pytest.raises(sc.SchemaMismatchError):
        service(tmp_path, StubStage(cols=list(reversed(CROSS_COLS))))                  # wrong order
    with pytest.raises(sc.SchemaMismatchError):
        service(tmp_path, surv=StubSurv(cols=SURV_COLS[:-1] + ["APOE4"]))              # a feature scoring cannot build
    with pytest.raises(sc.SchemaMismatchError):
        sc.ScoringService(StubStage(), StubSurv(), {"features": ["a", "b"]}, {}, None)  # schema disagrees with model


def test_scale_bug_is_caught_by_range_check(tmp_path):
    s = service(tmp_path)
    with pytest.raises(sc.SchemaMismatchError):
        s.surv_scale = 1_000_000.0                                                      # simulate a wrong scale in the schema
        s.analyze(visit())


def test_advanced_stage_hides_risk(tmp_path):
    later = dict(visit_date=date(2025, 1, 10))
    out = service(tmp_path, StubStage((0.05, 0.15, 0.80))).analyze(visit(**later), baseline=visit())
    assert out["stage"]["label"] == "Alzheimer's-consistent" and out["risk"]["available"] is False
    out2 = service(tmp_path).analyze(visit(clinical_cdr=1.0, **later), baseline=visit())
    assert out2["risk"]["available"] is False


def test_borderline_flag(tmp_path):
    out = service(tmp_path, StubStage((0.40, 0.45, 0.15))).analyze(visit())
    assert out["stage"]["borderline"] and any(f["code"] == "borderline_stage" for f in out["flags"])
    assert not service(tmp_path, StubStage((0.1, 0.8, 0.1))).analyze(visit())["stage"]["borderline"]


def test_second_visit_uses_baseline_icv_and_reports_progression(tmp_path):
    base = visit()
    later = visit(hippocampus_mm3=6500 * 0.94, ventricles_mm3=40000 * 1.01, entorhinal_mm3=2600 * 0.99, mmse=26,
                  icv_mm3=1_600_000, visit_date=date(2025, 1, 10), age=75)            # different ICV typed in on purpose
    out = service(tmp_path).analyze(later, baseline=base)
    assert out["icv"]["mm3"] == 1_450_000 and "baseline" in out["icv"]["source"]
    assert any(f["code"] == "icv_differs" for f in out["flags"])
    p = out["progression"]
    assert p["reliable"] and p["interval_years"] == pytest.approx(365 / 365.25, rel=0.01)
    hip = next(x for x in p["structures"] if x["structure"] == "Hippocampus")
    assert hip["change_pct"] == pytest.approx(-6.0, abs=1e-6)                          # pure volume change, ICV cancels
    assert p["fastest_structure"] == "Hippocampus" and p["mmse"]["change"] == -1
    assert out["risk"]["available"]                                                    # risk still shown on visit 2


def test_progression_vs_previous_when_a_third_visit_exists(tmp_path):
    v1, v2 = visit(), visit(visit_date=date(2025, 1, 10), hippocampus_mm3=6300)
    v3 = visit(visit_date=date(2026, 1, 10), hippocampus_mm3=6000)
    out = service(tmp_path).analyze(v3, baseline=v1, previous=v2)
    assert out["progression"] and out["progression_vs_previous"]
    assert out["progression"]["interval_years"] > out["progression_vs_previous"]["interval_years"]


def test_progression_needs_dates(tmp_path):
    with pytest.raises(sc.InputValidationError):
        service(tmp_path).analyze(visit(visit_date=None), baseline=visit())


def test_later_visit_before_baseline_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        service(tmp_path).analyze(visit(visit_date=date(2023, 1, 1)), baseline=visit())


def test_invalid_inputs_raise_with_all_reasons(tmp_path):
    with pytest.raises(sc.InputValidationError) as e:
        service(tmp_path).analyze(visit(age=12, mmse=40))   # implausible age + impossible MMSE
    assert len(e.value.result.errors) == 2


def test_age_outside_training_range_scores_with_a_visible_flag(tmp_path):
    """Flag and allow: a 30-year-old is outside 50-104 but is not an input error."""
    out = service(tmp_path).analyze(visit(age=30))
    assert any(f["code"] == "value_unusual" and "age" in f["message"] for f in out["flags"])


def test_missing_icv_is_an_error_but_mask_volume_works(tmp_path):
    with pytest.raises(sc.InputValidationError):
        service(tmp_path).analyze(visit(icv_mm3=None))
    proxy = tmp_path / "icv.json"
    proxy.write_text('{"intercept": -172952.9, "slope": 1.21161, "valid_MaskVol_range_mm3": [1103492.0, 1797828.0]}')
    out = service(tmp_path, icv_proxy_path=str(proxy)).analyze(visit(icv_mm3=None, mask_vol_mm3=1_300_000, volume_source="fastsurfer"))
    assert out["icv"]["source"] == "estimated_from_scan" and out["icv"]["mm3"] == pytest.approx(-172952.9 + 1.21161 * 1_300_000)
    assert any(f["code"] == "icv_estimated" for f in out["flags"])
    out2 = service(tmp_path, icv_proxy_path=str(proxy)).analyze(visit(icv_mm3=None, mask_vol_mm3=1_790_000, volume_source="fastsurfer"))
    assert not any(f["code"] == "icv_extrapolated" for f in out2["flags"])
    with pytest.raises(sc.InputValidationError):   # 0.9 L mask -> ICV about 0.92 L, below the plausible floor: rejected, not scored
        service(tmp_path, icv_proxy_path=str(proxy)).analyze(visit(icv_mm3=None, mask_vol_mm3=900_000, volume_source="fastsurfer"))


def test_risk_display_is_banded(tmp_path):
    out = service(tmp_path, surv=StubSurv(h=0.0735)).analyze(visit(visit_date=date(2025, 1, 10)), baseline=visit())
    assert out["risk"]["display"]["1"].startswith("about") and out["risk"]["display"]["1"].endswith("%")
    assert sc._band(0.01) == "under 5%" and sc._band(0.99) == "over 95%" and sc._band(0.19) == "about 20%"


def test_fusion_head_classifies_the_interval_with_the_saved_threshold(tmp_path):
    fusion = StubFusion(0.40)
    s = service(tmp_path, fusion_model=fusion,
                fusion_schema={"feature_cols": FUSION_COLS, "thresholds": {"f1_tuned": 0.2664}})
    later = visit(hippocampus_mm3=6200, ventricles_mm3=41000, visit_date=date(2025, 1, 10), age=75)
    out = s.analyze(later, baseline=visit())

    conv = out["interval_progression"]
    assert conv["available"] is True
    assert conv["threshold"] == pytest.approx(0.2664) and "f1_tuned" in conv["threshold_source"]
    assert conv["probability"] == pytest.approx(0.40)
    assert conv["decision"] == "progression likely in this interval"
    assert "retrospective" in conv["definition"] and "not a forecast" in conv["definition"]
    assert conv["interval_years"] == pytest.approx(365 / 365.25, rel=0.01)
    assert conv["explanation"]["available"] is False          # a stub has no calibrated folds

    X = fusion.seen
    assert list(X.columns) == FUSION_COLS
    assert X["Hippocampus_delta"].iloc[0] == pytest.approx((6200 - 6500) / 1_450_000)
    assert X["Hippocampus_rate"].iloc[0] == pytest.approx(((6200 - 6500) / 1_450_000) / (365 / 365.25), rel=0.01)
    assert X["MMSE_delta"].iloc[0] == pytest.approx(0.0)
    assert X["baseline_MMSCORE"].iloc[0] == pytest.approx(27.0)


def test_fusion_decision_respects_the_threshold(tmp_path):
    schema = {"feature_cols": FUSION_COLS, "thresholds": {"f1_tuned": 0.2664}}
    later = visit(visit_date=date(2025, 1, 10))
    low = service(tmp_path, fusion_model=StubFusion(0.20), fusion_schema=schema).analyze(later, baseline=visit())
    assert low["interval_progression"]["decision"] == "no progression detected in this interval"
    high = service(tmp_path, fusion_model=StubFusion(0.90), fusion_schema=schema).analyze(later, baseline=visit())
    assert high["interval_progression"]["decision"] == "progression likely in this interval"


def test_fusion_head_is_absent_when_the_artifact_is_not_loaded(tmp_path):
    out = service(tmp_path).analyze(visit(visit_date=date(2025, 1, 10)), baseline=visit())
    assert out["interval_progression"]["available"] is False
    assert "fusion_adni_v2" in out["interval_progression"]["reason"]


def test_dict_wrapped_artifacts_are_unwrapped_and_extras_are_listed(tmp_path):
    stage_artifact = {"model": StubStage(), "mci_threshold": None, "notes": "x"}
    surv_artifact = {"model": StubSurv()}
    s = sc.ScoringService(stage_artifact, surv_artifact, {"training_ranges": RANGES_CROSS},
                          {"volume_scaling": "volume / ICV * 1000", "training_ranges": RANGES_SURV}, reference(tmp_path))
    out = s.analyze(visit())
    assert out["stage"]["label"] == "MCI"
    assert out["model_versions"]["stage_artifact_extra_keys"] == ["mci_threshold", "notes"]   # not applied, but visible
    assert "survival_artifact_extra_keys" not in out["model_versions"]


def test_dict_without_a_model_fails_loudly():
    with pytest.raises(sc.SchemaMismatchError):
        sc.ScoringService({"weights": [1, 2, 3]}, StubSurv(), {}, {}, None)


def test_feature_list_stored_in_the_artifact_is_checked_too():
    bad = {"model": StubStage(), "feature_names": list(reversed(CROSS_COLS))}
    with pytest.raises(sc.SchemaMismatchError):
        sc.ScoringService(bad, StubSurv(), {}, {}, None)


def _svc_with(extras, tmp_path, probs, schema_extra=None):
    schema = {"training_ranges": RANGES_CROSS, **(schema_extra or {})}
    return sc.ScoringService({"model": StubStage(probs), **extras}, StubSurv(), schema,
                             {"volume_scaling": "volume / ICV * 1000", "training_ranges": RANGES_SURV}, reference(tmp_path))


def test_artifact_without_override_uses_argmax(tmp_path):
    s = _svc_with({"use_mci_threshold": False, "mci_threshold": None, "mci_class": 1}, tmp_path, (0.40, 0.30, 0.30))
    out = s.analyze(visit())
    assert out["stage"]["label"] == "Normal" and out["stage"]["decision_rule"] == "argmax"


def test_mci_threshold_override_is_applied_like_notebook_10(tmp_path):
    # argmax says Normal; MCI probability 0.30 reaches the 0.30 threshold, so the override says MCI
    s = _svc_with({"use_mci_threshold": True, "mci_threshold": 0.30, "mci_class": 1}, tmp_path, (0.40, 0.30, 0.30))
    out = s.analyze(visit())
    assert out["stage"]["label"] == "MCI" and out["stage"]["decision_rule"] == "MCI threshold 0.30"
    assert out["stage"]["second_choice"] == "Normal"
    # below the threshold the fallback compares only the two OTHER classes (Normal vs AD), as in notebook 10
    s2 = _svc_with({"use_mci_threshold": True, "mci_threshold": 0.50, "mci_class": 1}, tmp_path, (0.20, 0.45, 0.35))
    assert s2.analyze(visit())["stage"]["label"] == "Alzheimer's-consistent"


def test_threshold_rule_conflicts_fail_loudly(tmp_path):
    with pytest.raises(sc.SchemaMismatchError):
        _svc_with({"use_mci_threshold": True, "mci_threshold": None, "mci_class": 1}, tmp_path, (0.3, 0.4, 0.3))
    with pytest.raises(sc.SchemaMismatchError):
        _svc_with({"use_mci_threshold": False, "mci_class": 1}, tmp_path, (0.3, 0.4, 0.3), {"use_mci_threshold": True, "mci_threshold": 0.3})
