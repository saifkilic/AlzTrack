"""The extraction -> model contract.

backend/app/services/extraction.py reads specific keys out of `scan_summary` and maps them to
hippocampus_mm3 / ventricles_mm3 / entorhinal_mm3. Nothing else tested that contract, so a
renamed measure or a changed unit would only surface at scoring time.
"""
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

import extraction


def _seg(subject_dir: Path, counts: dict[int, int], shape=(10, 10, 10), zooms=(1.0, 1.0, 1.0)) -> Path:
    """Write <subject>/mri/aparc.DKTatlas+aseg.deep.mgz with `count` voxels per label."""
    data = np.zeros(shape, dtype=np.int16)
    flat = data.reshape(-1)
    i = 0
    for label, count in counts.items():
        flat[i:i + count] = label
        i += count
    path = subject_dir / "mri" / "aparc.DKTatlas+aseg.deep.mgz"
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.MGHImage(flat.reshape(shape).astype(np.float32), np.diag([*zooms, 1.0])), str(path))
    return path


FULL = {17: 10, 53: 10, 4: 20, 43: 20, 1006: 5, 2006: 5}


def test_both_hemispheres_are_summed_in_mm3(tmp_path):
    seg = _seg(tmp_path / "S1", FULL)
    vols = extraction.volumes_from_seg(seg)
    assert vols["Hippocampus"] == pytest.approx(20.0)
    assert vols["Ventricles_lateral"] == pytest.approx(40.0)
    assert vols["Entorhinal_DKT"] == pytest.approx(10.0)
    assert vols["_missing"] == []


def test_a_one_sided_segmentation_is_not_reported_as_the_total(tmp_path):
    """Regression: label 17 alone used to be returned as the whole hippocampus."""
    seg = _seg(tmp_path / "S1", {17: 8, 4: 20, 43: 20, 1006: 5, 2006: 5})
    vols = extraction.volumes_from_seg(seg)
    assert vols["Hippocampus"] is None
    assert any("Hippocampus" in m and "53" in m for m in vols["_missing"])
    assert vols["Ventricles_lateral"] == pytest.approx(40.0)


def test_scan_summary_exposes_the_keys_the_backend_maps(tmp_path):
    subject = tmp_path / "OAS2_0001_MR1"
    _seg(subject, FULL)
    row = extraction.scan_summary(subject)

    # backend/app/services/extraction.py: summary.get("Hippocampus") -> hippocampus_mm3, etc.
    for key in ("Hippocampus", "Ventricles_lateral", "Entorhinal_DKT", "MaskVol",
                "BrainSegVol", "ICV_true", "seg_file"):
        assert key in row, key
    assert row["ICV_true"] is None          # seg-only FastSurfer writes no ICV/eTIV
    assert row["_missing"] == []


def test_scan_summary_carries_the_missing_reason(tmp_path):
    subject = tmp_path / "S1"
    _seg(subject, {17: 8})                  # one hippocampal label, nothing else
    row = extraction.scan_summary(subject)
    assert row["Hippocampus"] is None
    assert row["Ventricles_lateral"] is None
    assert any("Hippocampus" in m for m in row["_missing"])


def test_label_ids_are_the_dkt_ones_the_models_were_built_with():
    assert extraction.LABELS["Hippocampus"] == [17, 53]
    assert extraction.LABELS["Ventricles_lateral"] == [4, 43]
    assert extraction.LABELS["Entorhinal_DKT"] == [1006, 2006]
