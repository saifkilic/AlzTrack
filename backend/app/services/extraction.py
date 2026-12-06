"""Extraction step for the worker: scan in -> volumes out.

Two jobs:
  1. Convert whatever the clinician uploaded into one 3D NIfTI volume
     (NIfTI/MGZ, Analyze pair, a single .dcm, or a zipped DICOM series via dcm2niix).
  2. Run FastSurfer seg-only on it and return the volumes the models consume.

The accepted extensions and their kinds come from ml/src/validation.py
(`SCAN_FORMATS`), which is also what the upload endpoint validates against, so
validation and extraction cannot disagree. `KIND_HANDLERS` must cover exactly the
kinds in that registry; tests assert it.

Never runs in the API request path: the visit stays `processing` until the job
finishes. Seg-only FastSurfer writes no ICV/eTIV, so `icv_mm3` is None and the
scoring service estimates it from MaskVol (ml/icv_proxy_v1.json).
"""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from ..config import ROOT, Settings

MAX_ARCHIVE_MEMBERS = 5000
MAX_ARCHIVE_BYTES = 2 * 1024 ** 3          # 2 GB uncompressed
DCM2NIIX_TIMEOUT_SECONDS = 1800


class ExtractionError(RuntimeError):
    """Conversion or extraction failed. The visit is marked failed and manual entry is offered."""


def _ml_src() -> Path:
    src = Path(os.environ.get("ML_SRC_PATH") or ROOT / "ml" / "src")
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    return src


_ml_src()
import validation as ml_validation      # noqa: E402  (ml/src/validation.py: the shared format registry)


# ----------------------------------------------------------------------------- conversion helpers
def _to_3d_nifti(src: str, out_path: str, force: bool = False) -> str:
    """Return a 3D NIfTI path: pass a real 3D volume through (unless `force`), squeeze a trailing
    length-1 axis, refuse a genuine 4D series (multi-volume) instead of handing it to FastSurfer."""
    import nibabel as nib
    import numpy as np

    img = nib.load(src)
    shape = img.shape
    if len(shape) == 4 and shape[3] > 1:
        raise ExtractionError(
            f"{os.path.basename(src)} contains {shape[3]} volumes (4D). Upload one 3D T1 volume, "
            "not a multi-volume series."
        )
    if len(shape) > 4:
        raise ExtractionError(f"{os.path.basename(src)} has shape {shape}; expected a single 3D volume")
    if len(shape) == 3 and not force:
        return src

    data = np.asarray(img.dataobj).squeeze()
    if data.ndim != 3:
        raise ExtractionError(f"could not reduce {os.path.basename(src)} to a 3D volume (shape {shape})")
    out = nib.Nifti1Image(data, img.affine)
    out.header.set_zooms(img.header.get_zooms()[:3])
    nib.save(out, out_path)
    return out_path


def _from_nifti(scan_path: str, work_dir: str, _settings: Settings) -> str:
    return _to_3d_nifti(scan_path, os.path.join(work_dir, "t1.nii.gz"))


def _from_analyze(scan_path: str, work_dir: str, _settings: Settings) -> str:
    base, ext = os.path.splitext(scan_path)
    sibling = base + (".img" if ext.lower() == ".hdr" else ".hdr")
    if not os.path.exists(sibling):
        raise ExtractionError(
            "Analyze volumes come as a .hdr/.img pair and both files are needed; "
            "upload them together in a .zip, or convert to .nii.gz"
        )
    # always write a real NIfTI: FastSurfer is given .nii/.mgz, not an Analyze pair
    return _to_3d_nifti(scan_path, os.path.join(work_dir, "t1.nii.gz"), force=True)


def _safe_extract(zip_path: str, dest: str) -> None:
    """Extract a zip, rejecting path traversal and oversized archives."""
    root = os.path.realpath(dest)
    with zipfile.ZipFile(zip_path) as archive:
        members = archive.infolist()
        if len(members) > MAX_ARCHIVE_MEMBERS:
            raise ExtractionError(f"archive has {len(members)} files; the limit is {MAX_ARCHIVE_MEMBERS}")
        total = sum(m.file_size for m in members)
        if total > MAX_ARCHIVE_BYTES:
            raise ExtractionError(f"archive expands to {total / 1e9:.1f} GB; the limit is "
                                  f"{MAX_ARCHIVE_BYTES / 1e9:.0f} GB")
        for member in members:
            target = os.path.realpath(os.path.join(dest, member.filename))
            if os.path.commonpath([root, target]) != root:
                raise ExtractionError(f"archive contains an unsafe path: {member.filename!r}")
        archive.extractall(dest)


def _find(root: str, suffixes: tuple[str, ...]) -> str | None:
    for current, _dirs, files in os.walk(root):
        for name in sorted(files):
            if name.lower().endswith(suffixes):
                return os.path.join(current, name)
    return None


def _find_dicom_dir(root: str) -> str | None:
    for current, _dirs, files in os.walk(root):
        if any(n.lower().endswith((".dcm", ".dicom")) or n.upper() == "DICOMDIR" for n in files):
            return current
    return None


def dcm2niix_path() -> str:
    exe = shutil.which("dcm2niix")
    if not exe:
        raise ExtractionError(
            "dcm2niix is not installed (or not on PATH), so DICOM cannot be converted. "
            "Install dcm2niix in the worker environment, or convert the series to NIfTI and upload that."
        )
    return exe


def _from_dicom(scan_path: str, work_dir: str, settings: Settings) -> str:
    """scan_path is either one .dcm file or a directory of slices."""
    if os.path.isdir(scan_path):
        dicom_dir = scan_path
    else:
        dicom_dir = os.path.join(work_dir, "dicom_in")
        os.makedirs(dicom_dir, exist_ok=True)
        shutil.copy2(scan_path, os.path.join(dicom_dir, os.path.basename(scan_path)))

    exe = dcm2niix_path()
    out_dir = os.path.join(work_dir, "dcm2niix")
    os.makedirs(out_dir, exist_ok=True)
    cmd = [exe, "-z", "y", "-b", "y", "-f", "t1", "-o", out_dir, dicom_dir]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=min(settings.extraction_timeout_seconds, DCM2NIIX_TIMEOUT_SECONDS))
    except subprocess.TimeoutExpired as exc:
        raise ExtractionError("dcm2niix timed out converting the DICOM series") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[:400]
        raise ExtractionError(f"dcm2niix failed (exit {proc.returncode}): {detail}")

    produced = sorted(glob.glob(os.path.join(out_dir, "*.nii.gz")) or glob.glob(os.path.join(out_dir, "*.nii")),
                      key=os.path.getsize, reverse=True)
    if not produced:
        raise ExtractionError("dcm2niix produced no NIfTI output; the archive may not contain a DICOM series")
    return _to_3d_nifti(produced[0], os.path.join(work_dir, "t1.nii.gz"))


def _from_zip(scan_path: str, work_dir: str, settings: Settings) -> str:
    dest = os.path.join(work_dir, "unzipped")
    os.makedirs(dest, exist_ok=True)
    _safe_extract(scan_path, dest)

    nifti = _find(dest, (".nii.gz", ".nii", ".mgz", ".mgh"))
    if nifti:
        return _to_3d_nifti(nifti, os.path.join(work_dir, "t1.nii.gz"))
    analyze = _find(dest, (".hdr",))
    if analyze:
        return _from_analyze(analyze, work_dir, settings)
    if _find(dest, (".img",)):
        raise ExtractionError("the archive contains an Analyze .img without its .hdr partner; "
                              "include both files, or convert to .nii.gz")
    dicom_dir = _find_dicom_dir(dest)
    if dicom_dir:
        return _from_dicom(dicom_dir, work_dir, settings)
    raise ExtractionError(
        "the archive contains no NIfTI/MGZ/Analyze volume and no DICOM slices. "
        "Upload a zipped DICOM series, or a .nii.gz"
    )


# One handler per kind in ml/src/validation.py SCAN_FORMATS (tests keep the two in sync).
KIND_HANDLERS = {
    "nifti": _from_nifti,
    "mgz": _from_nifti,
    "analyze": _from_analyze,
    "dicom_file": _from_dicom,
    "dicom_zip": _from_zip,
}


def prepare_volume(scan_path: str, work_dir: str, settings: Settings) -> str:
    """Convert any supported upload into one 3D NIfTI volume."""
    kind = ml_validation.scan_kind(scan_path)
    if kind is None or kind not in KIND_HANDLERS:
        raise ExtractionError(f"unsupported scan type {os.path.splitext(scan_path)[1] or '(none)'}. "
                              f"{ml_validation.SUPPORTED_SCAN_HINT}")
    os.makedirs(work_dir, exist_ok=True)
    return KIND_HANDLERS[kind](scan_path, work_dir, settings)


def extract_volumes(scan_path: str, subject_id: str, settings: Settings, work_dir: str,
                    overlay_dest: str | None = None) -> dict:
    """Convert + run FastSurfer seg-only, generate ROI overlay, then return volumes and overlay path."""
    _ml_src()
    import extraction as ml_extraction

    t1 = prepare_volume(scan_path, work_dir, settings)
    fs_out = os.path.join(work_dir, "fastsurfer")
    cmd = ml_extraction.fastsurfer_command(
        t1, subject_id, fs_out,
        device="cuda" if settings.extraction_use_gpu else "cpu",
        fastsurfer_dir=settings.fastsurfer_home or "FastSurfer",
    )

    started = time.time()
    try:
        proc = subprocess.run(cmd, timeout=settings.extraction_timeout_seconds)
    except FileNotFoundError as exc:
        raise ExtractionError(
            "FastSurfer not found. Set FASTSURFER_HOME to the checkout that contains run_fastsurfer.sh "
            "(and use manual volume entry until it is available)."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise ExtractionError(f"FastSurfer exceeded EXTRACTION_TIMEOUT_SECONDS "
                              f"({settings.extraction_timeout_seconds}s)") from exc
    seconds = time.time() - started
    if proc.returncode != 0:
        raise ExtractionError(f"FastSurfer exited with code {proc.returncode}")

    subject_dir = os.path.join(fs_out, subject_id)
    try:
        summary = ml_extraction.scan_summary(subject_dir)
    except FileNotFoundError as exc:
        raise ExtractionError(f"FastSurfer finished but produced no segmentation: {exc}") from exc

    volumes = {
        "hippocampus_mm3": summary.get("Hippocampus"),
        "ventricles_mm3": summary.get("Ventricles_lateral"),
        "entorhinal_mm3": summary.get("Entorhinal_DKT"),
    }
    missing = [k for k, v in volumes.items() if v is None]
    if missing:
        # A one-sided label set is None here (not half the structure): say which labels were absent.
        detail = summary.get("_missing") or []
        raise ExtractionError(f"segmentation is missing structures: {missing}" +
                             (f" ({'; '.join(detail)})" if detail else ""))

    # Generate ROI overlay image (Coronal, Axial, Sagittal panels). Failure is non-fatal: the
    # volumes are already good, so the visit still scores, but the reason is returned and stored.
    overlay_path = None
    overlay_error = None
    seg_path = ml_extraction.find_segmentation(subject_dir)
    if seg_path and os.path.exists(seg_path):
        target_overlay = overlay_dest or os.path.join(work_dir, "roi_overlay.png")
        orig_candidate = os.path.join(subject_dir, "mri", "orig.mgz")
        t1_for_overlay = orig_candidate if os.path.exists(orig_candidate) else t1
        try:
            overlay_path = ml_extraction.generate_roi_overlay(
                t1_for_overlay, seg_path, target_overlay, volumes=volumes, scan_id=subject_id
            )
        except Exception as exc:  # noqa: BLE001 - recorded in overlay_error, not swallowed
            # Bounded: this string is stored in the DB and returned to API clients.
            overlay_error = f"{type(exc).__name__}: {exc}".replace("\n", " ")[:300]
    else:
        overlay_error = "FastSurfer produced no segmentation file to render the overlay from"

    return {
        **volumes,
        "mask_vol_mm3": summary.get("MaskVol"),
        "icv_mm3": summary.get("ICV_true"),      # normally None in seg-only mode
        "extraction_seconds": round(seconds, 1),
        "seg_file": summary.get("seg_file"),
        "subject_dir": subject_dir,
        "overlay_path": overlay_path,
        "overlay_error": overlay_error,
    }
