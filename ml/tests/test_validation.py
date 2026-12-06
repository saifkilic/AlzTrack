import pytest
import validation as v

GOOD = dict(hippocampus_mm3=7000, ventricles_mm3=40000, entorhinal_mm3=3000, icv_mm3=1_500_000, mmse=27, age=74,
            sex="Female", education_years=16, volume_source="manual")


def test_good_input_ok():
    assert v.validate_visit_inputs(GOOD).ok


def test_age_outside_model_range_is_flagged_but_still_scored():
    """Design says 'flag and allow': a 49-year-old is a real patient, not an error."""
    for age in (40, 49, 105):
        r = v.validate_visit_inputs({**GOOD, "age": age})
        assert r.ok, age
        assert any("outside the range the models were built on" in w for w in r.warnings), age


def test_implausible_age_is_an_error():
    assert not v.validate_visit_inputs({**GOOD, "age": 12}).ok


@pytest.mark.parametrize("key,val", [("age", 12), ("age", 200), ("mmse", 35), ("mmse", -1), ("education_years", 40),
                                     ("hippocampus_mm3", 7.0), ("icv_mm3", 1500), ("sex", "other"), ("volume_source", "scan")])
def test_bad_values_are_errors(key, val):
    assert not v.validate_visit_inputs({**GOOD, key: val}).ok


def test_missing_and_nan_are_errors():
    g = dict(GOOD); del g["mmse"]
    assert not v.validate_visit_inputs(g).ok
    assert not v.validate_visit_inputs({**GOOD, "age": float("nan")}).ok


def test_unusual_but_possible_is_only_a_warning():
    r = v.validate_visit_inputs({**GOOD, "hippocampus_mm3": 10_961})
    assert r.ok and any("hippocampus" in w for w in r.warnings)


def test_age_limits_are_configurable():
    assert v.validate_visit_inputs({**GOOD, "age": 45}, age_min=40).ok


RANGES = {"Hippocampus_norm": {"min": 0.002, "p1": 0.003, "p99": 0.006, "max": 0.008}}


def test_scale_bug_is_an_error_not_a_warning():
    out = v.check_feature_ranges({"Hippocampus_norm": 4.5}, RANGES)          # x1000 by mistake
    assert out and out[0]["severity"] == "error"
    assert v.check_feature_ranges({"Hippocampus_norm": 0.0075}, RANGES)[0]["severity"] == "warning"
    assert v.check_feature_ranges({"Hippocampus_norm": 0.0045}, RANGES) == []
    assert v.check_feature_ranges({"Hippocampus_norm": 99}, None) == []


def test_flat_images_rejected_with_manual_entry_offer():
    for name in ("scan.jpg", "x.PNG", "report.pdf"):
        r = v.validate_scan_path(name)
        assert not r.ok and "manually" in r.errors[0]
    assert v.validate_scan_path("t1.nii.gz").ok and v.validate_scan_path("t1.mgz").ok
    assert not v.validate_scan_path("notes.txt").ok


def test_mask_volume_can_stand_in_for_icv():
    without_icv = {k: val for k, val in GOOD.items() if k != "icv_mm3"}
    assert not v.validate_visit_inputs(without_icv).ok                       # neither ICV nor MaskVol
    assert v.validate_visit_inputs({**without_icv, "mask_vol_mm3": 1_500_000}).ok
    assert v.validate_visit_inputs({**without_icv, "icv_mm3": 1_500_000}).ok


def test_scan_formats_are_one_registry():
    kinds = {"nifti", "mgz", "analyze", "dicom_file", "dicom_zip"}
    assert set(v.SCAN_FORMATS.values()) == kinds
    for name in ("t1.nii", "t1.nii.gz", "t1.mgz", "t1.mgh", "scan.hdr", "scan.img",
                 "slice.dcm", "study.dicom", "series.zip"):
        assert v.scan_kind(name) in kinds, name
    for name in ("t1.nii", "t1.nii.gz", "t1.mgz", "t1.mgh",
                 "slice.dcm", "study.dicom", "series.zip"):
        assert v.validate_scan_path(name).ok, name


def test_a_lone_analyze_half_is_rejected():
    # .hdr alone and .img alone are equally unusable, so both are refused at upload
    for name, partner in (("scan.img", ".hdr"), ("scan.hdr", ".img")):
        r = v.validate_scan_path(name)
        assert not r.ok, name
        assert partner in r.errors[0], name
        assert v.scan_kind(name) == "analyze"       # still valid inside a zip, where the pair can exist


def test_unsupported_volumetric_formats_are_rejected():
    for name in ("scan.nrrd", "scan.mha", "scan.mnc", "series.tar.gz", "scan"):
        assert v.scan_kind(name) is None
        assert not v.validate_scan_path(name).ok
