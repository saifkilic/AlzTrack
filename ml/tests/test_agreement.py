"""Tests for ml/src/agreement.py: voxel counting, Bland-Altman maths, pairing and guards."""
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

import agreement


def _write_seg(path: Path, counts: dict[int, int], shape=(8, 8, 8), zooms=(1.0, 1.0, 1.0)) -> Path:
    data = np.zeros(shape, dtype=np.int16)
    i = 0
    flat = data.reshape(-1)
    for label, count in counts.items():
        flat[i:i + count] = label
        i += count
    data = flat.reshape(shape)
    # .mgz is FreeSurfer's format; nibabel writes it via MGHImage (float32 only).
    if path.suffix == ".mgz":
        img = nib.MGHImage(data.astype(np.float32), np.diag([*zooms, 1.0]))
    else:
        img = nib.Nifti1Image(data, np.diag([*zooms, 1.0]))
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(img, str(path))
    return path


def test_volume_counts_only_the_requested_labels(tmp_path):
    seg = _write_seg(tmp_path / "seg.mgz", {17: 10, 53: 6, 4: 99})
    assert agreement.volume_mm3(seg, (17, 53)) == pytest.approx(16.0)
    assert agreement.volume_mm3(seg, (4,)) == pytest.approx(99.0)


def test_volume_scales_with_voxel_size(tmp_path):
    seg = _write_seg(tmp_path / "seg2.mgz", {1006: 8}, zooms=(2.0, 1.5, 1.0))
    assert agreement.volume_mm3(seg, (1006,)) == pytest.approx(8 * 3.0)


def test_bland_altman_of_identical_measurements_is_zero():
    result = agreement.bland_altman([(100.0, 100.0), (200.0, 200.0), (300.0, 300.0)])
    assert result.n == 3
    assert result.bias_mm3 == pytest.approx(0.0)
    assert result.loa_low_mm3 == pytest.approx(0.0, abs=1e-9)
    assert result.mean_abs_pct == pytest.approx(0.0)
    assert result.r == pytest.approx(1.0)


def test_bland_altman_reports_signed_bias_and_limits():
    pairs = [(110.0, 100.0), (220.0, 200.0), (330.0, 300.0)]   # FastSurfer 10% high
    result = agreement.bland_altman(pairs)
    assert result.bias_mm3 == pytest.approx(20.0)
    assert result.loa_low_mm3 < result.bias_mm3 < result.loa_high_mm3
    assert result.mean_abs_pct == pytest.approx(10.0, abs=0.1)


def test_bland_altman_needs_two_subjects():
    with pytest.raises(ValueError, match="at least two"):
        agreement.bland_altman([(1.0, 1.0)])


def test_compare_subject_matches_same_labels_across_pipelines(tmp_path):
    fast = _write_seg(tmp_path / "fast" / "S1" / "mri" / "aparc.DKTatlas+aseg.deep.mgz",
                      {17: 12, 53: 12, 4: 30, 43: 30, 1006: 5, 2006: 5})
    _write_seg(tmp_path / "recon" / "S1" / "mri" / "aparc+aseg.mgz",
               {17: 10, 53: 10, 4: 30, 43: 30, 1006: 5, 2006: 5})
    fast.rename(fast.with_name("aparc.DKTatlas+aseg.deep.withCC.mgz"))

    values = agreement.compare_subject(tmp_path / "fast" / "S1", tmp_path / "recon" / "S1")
    assert values["hippocampus"] == pytest.approx((24.0, 20.0))
    assert values["ventricles"] == pytest.approx((60.0, 60.0))
    assert values["entorhinal"] == pytest.approx((10.0, 10.0))


def test_compare_subject_rejects_a_grid_mismatch(tmp_path):
    _write_seg(tmp_path / "fast" / "S1" / "mri" / "aparc.DKTatlas+aseg.deep.mgz", {17: 4}, shape=(8, 8, 8))
    _write_seg(tmp_path / "recon" / "S1" / "mri" / "aparc+aseg.mgz", {17: 4}, shape=(9, 9, 9))
    with pytest.raises(ValueError, match="grid mismatch"):
        agreement.compare_subject(tmp_path / "fast" / "S1", tmp_path / "recon" / "S1")


def test_find_seg_prefers_the_cc_painted_segmentation(tmp_path):
    plain = _write_seg(tmp_path / "S1" / "mri" / "aparc.DKTatlas+aseg.deep.mgz", {17: 1})
    cc = _write_seg(tmp_path / "S1" / "mri" / "aparc.DKTatlas+aseg.deep.withCC.mgz", {17: 2})
    assert agreement.find_seg(tmp_path / "S1", agreement.FASTSURFER_SEG_NAMES) == cc
    cc.unlink()
    assert agreement.find_seg(tmp_path / "S1", agreement.FASTSURFER_SEG_NAMES) == plain


def test_collect_with_subjects_keeps_rows_with_their_own_subject(tmp_path, capsys):
    """Regression: with S2 unpaired, per-subject rows must not shift onto S3."""
    for sid, hippo in (("S1", 10), ("S2", 20), ("S3", 30)):
        _write_seg(tmp_path / "fast" / sid / "mri" / "aparc.DKTatlas+aseg.deep.mgz",
                   {17: hippo, 4: 5, 1006: 2})
    for sid, hippo in (("S1", 10), ("S3", 30)):
        _write_seg(tmp_path / "recon" / sid / "mri" / "aparc+aseg.mgz", {17: hippo, 4: 5, 1006: 2})

    subjects, pairs, rows = agreement.collect_with_subjects(tmp_path / "fast", tmp_path / "recon")
    assert subjects == ["S1", "S3"]
    assert "S2" in capsys.readouterr().out
    assert all(len(values) == 2 for values in pairs.values())

    hippo_rows = {row["subject"]: row for row in rows if row["structure"] == "hippocampus"}
    assert set(hippo_rows) == {"S1", "S3"}
    assert hippo_rows["S1"]["fastsurfer_mm3"] == pytest.approx(10.0)
    assert hippo_rows["S3"]["fastsurfer_mm3"] == pytest.approx(30.0)
    assert hippo_rows["S3"]["recon_all_mm3"] == pytest.approx(30.0)
    assert len(rows) == len(subjects) * len(agreement.STRUCTURES)


def test_main_writes_the_csv_and_plot(tmp_path, capsys):
    """Regression: main() used `per_structure` without ever building it (NameError)."""
    for sid, hippo in (("S1", 10), ("S2", 12), ("S3", 14)):
        _write_seg(tmp_path / "fast" / sid / "mri" / "aparc.DKTatlas+aseg.deep.mgz",
                   {17: hippo, 53: hippo, 4: 5, 43: 5, 1006: 2, 2006: 2})
        _write_seg(tmp_path / "recon" / sid / "mri" / "aparc+aseg.mgz",
                   {17: hippo - 1, 53: hippo - 1, 4: 5, 43: 5, 1006: 2, 2006: 2})

    out = tmp_path / "reports" / "agreement.csv"
    assert agreement.main(["--fastsurfer", str(tmp_path / "fast"),
                           "--recon", str(tmp_path / "recon"), "--out", str(out)]) == 0
    assert out.exists()
    text = out.read_text()
    for structure in agreement.STRUCTURES:
        assert structure in text
    assert out.with_suffix(".png").exists()
    assert "hippocampus" in capsys.readouterr().out


def test_collect_skips_subjects_without_recon_all(tmp_path, capsys):
    _write_seg(tmp_path / "fast" / "S1" / "mri" / "aparc.DKTatlas+aseg.deep.mgz", {17: 4, 4: 4, 1006: 4})
    _write_seg(tmp_path / "fast" / "S2" / "mri" / "aparc.DKTatlas+aseg.deep.mgz", {17: 4, 4: 4, 1006: 4})
    _write_seg(tmp_path / "recon" / "S1" / "mri" / "aparc+aseg.mgz", {17: 4, 4: 4, 1006: 4})

    pairs = agreement.collect(tmp_path / "fast", tmp_path / "recon")
    assert all(len(values) == 1 for values in pairs.values())
    assert "S2" in capsys.readouterr().out
