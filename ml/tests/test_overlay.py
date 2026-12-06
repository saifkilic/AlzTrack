"""Tests for ml/src/overlay.py: slice selection, overlay generation, and file outputs."""
import os
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

import overlay


def test_find_roi_slices_finds_correct_max_cross_section():
    shape = (60, 70, 80)
    seg = np.zeros(shape, dtype=int)

    # Place hippocampus at specific slices
    # Hippocampus IDs: 17, 53
    # Max coronal cross section at y = 42
    seg[25:35, 42, 30:40] = 17
    seg[26:34, 42, 31:39] = 53
    seg[28:32, 40, 32:38] = 17  # smaller at y=40

    # Max ventricular at y = 50, z = 55
    seg[20:30, 50, 50:60] = 4
    seg[30:40, 50, 50:60] = 43

    slices = overlay.find_roi_slices(seg)
    assert slices["coronal_hippo"] == 42
    assert slices["coronal_vent"] == 50


def test_radiological_flip_puts_patient_left_on_image_right():
    """RAS column 0 is the patient's LEFT; radiological display mirrors it so 'R' is correct."""
    a = np.zeros((2, 4))
    a[:, 0] = 1.0
    flipped = overlay._orient_slice(a, flip_h=True)
    assert flipped[:, -1].all() and not flipped[:, 0].any()
    assert overlay._orient_slice(a, flip_h=False) is a
    # Coronal/axial carry "R/L" edge labels and must be mirrored; sagittal carries "P/A".
    assert overlay.VIEW_FLIP_H["coronal"] is True
    assert overlay.VIEW_FLIP_H["axial"] is True
    assert overlay.VIEW_FLIP_H["sagittal"] is False


def test_find_roi_slices_handles_empty_segmentation():
    seg = np.zeros((50, 50, 50), dtype=int)
    slices = overlay.find_roi_slices(seg)
    assert "coronal_hippo" in slices
    assert "coronal_vent" in slices
    assert "axial_vent" in slices


def test_render_overlay_grid_produces_valid_png(tmp_path: Path):
    shape = (50, 50, 50)
    t1 = np.random.uniform(0.1, 0.9, size=shape)
    seg = np.zeros(shape, dtype=int)
    seg[15:25, 20:30, 20:30] = 17
    seg[25:35, 20:30, 20:30] = 4
    seg[10:15, 15:25, 10:20] = 1006

    vols = {
        "hippocampus_mm3": 4200.0,
        "ventricles_mm3": 28000.0,
        "entorhinal_mm3": 1600.0,
    }
    out_file = tmp_path / "roi_test.png"
    result = overlay.render_overlay_grid(t1, seg, out_file, volumes=vols, scan_id="PATIENT_XYZ")

    assert os.path.exists(result)
    assert os.path.getsize(result) > 50000  # valid multi-panel image > 50 KB


def test_generate_roi_overlay_end_to_end_with_nifti(tmp_path: Path):
    shape = (40, 40, 40)
    affine = np.eye(4)

    t1_data = np.random.uniform(0.2, 0.8, size=shape).astype(np.float32)
    seg_data = np.zeros(shape, dtype=np.int32)
    seg_data[10:20, 15:25, 15:25] = 17
    seg_data[20:30, 15:25, 15:25] = 53
    seg_data[12:28, 25:35, 20:30] = 4

    t1_path = str(tmp_path / "t1.nii.gz")
    seg_path = str(tmp_path / "seg.nii.gz")
    out_png = str(tmp_path / "overlay.png")

    nib.save(nib.Nifti1Image(t1_data, affine), t1_path)
    nib.save(nib.Nifti1Image(seg_data, affine), seg_path)

    vols = {"hippocampus_mm3": 5100.0, "ventricles_mm3": 32000.0, "entorhinal_mm3": 1900.0}
    saved_path = overlay.generate_roi_overlay(t1_path, seg_path, out_png, volumes=vols)

    assert os.path.exists(saved_path)
    assert os.path.getsize(saved_path) > 10000


def test_generate_roi_overlay_handles_missing_inputs(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="T1 scan not found"):
        overlay.generate_roi_overlay(tmp_path / "nonexistent_t1.nii.gz", tmp_path / "seg.nii.gz", tmp_path / "out.png")
