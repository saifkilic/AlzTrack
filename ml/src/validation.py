"""
ml/src/validation.py

Input validation shared by the ml pipeline and backend/app/services/validation.py.
Covers: clinical field checks, age range, volume plausibility, feature-range (scale) checks, scan file type.
Pure Python, no model loading.

Bounds are CHOICES, not standards:
  HARD  = values no real adult scan should produce -> error (generous, set by me, adjust if a real case trips them)
  SOFT  = ADNI 1st-99th percentile of the RAW volumes (from the extraction audit) -> warning only
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

HARD = {  # mm^3
    "hippocampus_mm3": (2_000, 14_000),         # left + right
    "ventricles_mm3": (3_000, 250_000),         # left + right lateral ventricles
    "entorhinal_mm3": (800, 9_000),             # left + right, DKT label voxel count
    "icv_mm3": (1_000_000, 2_300_000),
}
SOFT = {
    "hippocampus_mm3": (4_230, 9_302),
    "ventricles_mm3": (10_141, 114_938),
    "entorhinal_mm3": (1_522, 5_512),
}
AGE_HARD = (18, 110)   # implausible for an adult brain scan -> error; inside this, out-of-model-range is a warning
REQUIRED = ["hippocampus_mm3", "ventricles_mm3", "entorhinal_mm3", "mmse", "age", "sex", "education_years"]
VOLUME_SOURCES = {"fastsurfer", "manual"}
MANUAL_ENTRY_HINT = "You can enter the volumes manually instead."

# --------------------------------------------------------------------------- scan formats
# ONE registry, used by validate_scan_path here AND by
# backend/app/services/extraction.py (which has one handler per kind). Adding a
# format means adding a kind there too; ml/tests + backend/tests assert the two
# lists stay identical, so validation and extraction cannot disagree.
SCAN_FORMATS = {
    ".nii": "nifti",
    ".nii.gz": "nifti",
    ".mgz": "mgz",
    ".mgh": "mgz",
    ".hdr": "analyze",
    ".img": "analyze",
    ".dcm": "dicom_file",
    ".dicom": "dicom_file",
    ".zip": "dicom_zip",          # zipped DICOM series (also works for a zipped NIfTI/Analyze volume)
}
SCAN_ACCEPT_EXT = tuple(SCAN_FORMATS)
SCAN_REJECT_EXT = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tif", ".tiff", ".pdf", ".webp"}
SUPPORTED_SCAN_HINT = ("Use NIfTI (.nii/.nii.gz), MGZ, an Analyze .hdr/.img pair, a .dcm file, "
                       "or a .zip of a DICOM series. Or enter the volumes manually instead.")


def _split_scan_ext(name: str) -> str:
    lower = name.lower()
    if lower.endswith(".nii.gz"):
        return ".nii.gz"
    return os.path.splitext(lower)[1]


def scan_kind(path: str) -> Optional[str]:
    """Kind of volumetric input, or None if the name is not a supported scan."""
    return SCAN_FORMATS.get(_split_scan_ext(os.path.basename(str(path))))


@dataclass
class ValidationResult:
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def normalize_sex(value: Any) -> str:
    s = str(value).strip().lower()
    if s in ("male", "m", "0"):
        return "Male"
    if s in ("female", "f", "1"):
        return "Female"
    raise ValueError(f"sex must be Male or Female, got {value!r}")


def _num(v: Mapping, key: str, res: ValidationResult) -> Optional[float]:
    if v.get(key) is None:
        res.errors.append(f"{key} is required")
        return None
    try:
        x = float(v[key])
    except (TypeError, ValueError):
        res.errors.append(f"{key} must be a number, got {v[key]!r}")
        return None
    if not math.isfinite(x):
        res.errors.append(f"{key} must be finite")
        return None
    return x


def validate_visit_inputs(v: Mapping[str, Any], age_min: float = 50, age_max: float = 104) -> ValidationResult:
    """v uses the keys in REQUIRED, plus optional volume_source / icv_source. Volumes are raw mm^3."""
    res = ValidationResult()
    x = {k: _num(v, k, res) for k in REQUIRED if k != "sex"}
    # ICV is required by the models, but it may come from the scan instead of the clinician:
    # either a measured icv_mm3, or mask_vol_mm3 (FastSurfer MaskVol) for the calibrated proxy.
    if v.get("icv_mm3") is not None:
        x["icv_mm3"] = _num(v, "icv_mm3", res)
    elif v.get("mask_vol_mm3") is not None:
        x["mask_vol_mm3"] = _num(v, "mask_vol_mm3", res)
    else:
        res.errors.append("icv_mm3 is required (or mask_vol_mm3 with an ICV proxy configured)")
    try:
        normalize_sex(v.get("sex"))
    except ValueError as e:
        res.errors.append(str(e))
    for k, (lo, hi) in HARD.items():
        if x.get(k) is not None and not (lo <= x[k] <= hi):
            res.errors.append(f"{k} = {x[k]:,.0f} is outside the plausible range [{lo:,}, {hi:,}] mm3 (wrong unit or bad extraction?)")
    for k, (lo, hi) in SOFT.items():
        if x.get(k) is not None and not (lo <= x[k] <= hi) and HARD[k][0] <= x[k] <= HARD[k][1]:
            res.warnings.append(f"{k} = {x[k]:,.0f} is outside the usual ADNI range [{lo:,}, {hi:,}] mm3")
    if x.get("mmse") is not None and not (0 <= x["mmse"] <= 30):
        res.errors.append(f"mmse must be between 0 and 30, got {x['mmse']}")
    if x.get("education_years") is not None and not (0 <= x["education_years"] <= 30):
        res.errors.append(f"education_years must be between 0 and 30, got {x['education_years']}")
    if x.get("age") is not None:
        # The design says "flag and allow", not "reject": a 49-year-old is a real patient and the
        # score is still the model's best estimate, but it must be visibly out of the trained range.
        # Only an implausible age (bad parse, wrong unit) is an error.
        if not (AGE_HARD[0] <= x["age"] <= AGE_HARD[1]):
            res.errors.append(f"age {x['age']:g} is outside the plausible adult range "
                              f"[{AGE_HARD[0]}, {AGE_HARD[1]}]")
        elif not (age_min <= x["age"] <= age_max):
            res.warnings.append(f"age {x['age']:g} is outside the range the models were built on "
                                f"({age_min:g}-{age_max:g}); the score is shown with an out-of-range flag")
    src = v.get("volume_source")
    if src is not None and src not in VOLUME_SOURCES:
        res.errors.append(f"volume_source must be one of {sorted(VOLUME_SOURCES)}, got {src!r}")
    return res


def check_feature_ranges(features: Mapping[str, float], ranges: Optional[Mapping[str, Mapping[str, float]]]) -> list:
    """Compares MODEL-SCALE features with the training ranges stored in the schema sidecar.
    'error' = far outside (value > 5x max or < 0.2x min) which almost always means a scale/unit bug.
    'warning' = outside the 1st-99th percentile."""
    out = []
    if not ranges:
        return out
    for name, val in features.items():
        r = ranges.get(name)
        if r is None:
            continue
        lo, hi, mn, mx = r["p1"], r["p99"], r["min"], r["max"]
        if mx > 0 and mn > 0 and (val > 5 * mx or val < 0.2 * mn):
            out.append({"feature": name, "value": float(val), "severity": "error", "p1": lo, "p99": hi})
        elif not (lo <= val <= hi):
            out.append({"feature": name, "value": float(val), "severity": "warning", "p1": lo, "p99": hi})
    return out


def validate_scan_path(path: str) -> ValidationResult:
    """File-type check only (no image reading here). Flat images are rejected with the manual-entry offer.

    Uses the same SCAN_FORMATS registry as the extraction handler map, so a name that
    passes here is a name the worker knows how to convert.
    """
    res = ValidationResult()
    name = os.path.basename(str(path))
    ext = _split_scan_ext(name)
    if ext in SCAN_REJECT_EXT:
        res.errors.append(f"{ext} is a flat image, not a volumetric T1 scan. {MANUAL_ENTRY_HINT}")
    elif os.path.isdir(path):
        res.warnings.append("directory input: DICOM series folders must be uploaded as a .zip archive")
        if scan_kind(os.path.join(str(path), "x.dcm")) is None:      # a directory is only valid as a DICOM series
            res.errors.append(f"cannot tell the format of a directory. {SUPPORTED_SCAN_HINT}")
    elif ext in (".hdr", ".img"):
        # Analyze stores geometry in .hdr and pixels in .img; either half alone is unusable.
        partner = ".img" if ext == ".hdr" else ".hdr"
        res.errors.append(f"an Analyze {ext} file cannot be used without its {partner} partner. "
                          "Upload both together in a .zip, or convert to .nii/.nii.gz. " + MANUAL_ENTRY_HINT)
    elif scan_kind(name) is None:
        res.errors.append(f"unsupported file type {ext or '(none)'}. {SUPPORTED_SCAN_HINT}")
    return res
