"""API + worker tests: auth, patients, manual visits, scan rejection, job running, reviews."""
from __future__ import annotations

import os
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
from nibabel import Nifti1Image, load, save

from app.config import Settings
from app.db.models import Visit, VisitFeatures
from app.services import extraction as extraction_service
from app.services.uploads import UploadTooLarge, save_upload
from app.worker import tasks


def make_patient(client, headers, mrn="MRN-001"):
    response = client.post("/patients", headers=headers, json={
        "mrn": mrn, "first_name": "Ada", "last_name": "Lovelace", "sex": "F",
        "date_of_birth": "1945-06-10", "education_years": 16,
    })
    assert response.status_code == 201, response.text
    return response.json()["id"]


def add_manual_visit(client, headers, patient_id, **overrides):
    payload = {
        "visit_date": "2024-03-01", "mmse": 27,
        "hippocampus_mm3": 7000, "ventricles_mm3": 40000, "entorhinal_mm3": 3000, "icv_mm3": 1_450_000,
    }
    payload.update(overrides)
    return client.post(f"/patients/{patient_id}/visits", headers=headers, json=payload)


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_endpoints_require_auth(client):
    assert client.get("/patients").status_code == 401


def test_register_login_me(client, auth_headers):
    me = client.get("/auth/me", headers=auth_headers)
    assert me.status_code == 200 and me.json()["email"] == "doc@example.com"
    assert me.json()["role"] == "admin"          # first account bootstraps the workspace


def test_patient_creation_and_duplicate_mrn(client, auth_headers):
    make_patient(client, auth_headers)
    duplicate = client.post("/patients", headers=auth_headers, json={
        "mrn": "MRN-001", "first_name": "Grace", "last_name": "Hopper", "sex": "F",
    })
    assert duplicate.status_code == 409
    assert len(client.get("/patients", headers=auth_headers).json()) == 1


def test_manual_visit_is_queued_with_features_and_a_job(client, auth_headers):
    patient_id = make_patient(client, auth_headers)
    created = add_manual_visit(client, auth_headers, patient_id)
    assert created.status_code == 202, created.text
    body = created.json()
    assert body["status"] == "queued" and body["has_features"] is True

    detail = client.get(f"/visits/{body['id']}", headers=auth_headers).json()
    assert detail["features"]["volume_source"] == "manual"
    assert detail["features"]["age_at_visit"] == pytest.approx(78.7, abs=0.1)   # age at the visit, not today
    assert len(detail["reviews"]) == 0


def test_manual_volume_validation_rejects_implausible_values(client, auth_headers):
    patient_id = make_patient(client, auth_headers)
    response = add_manual_visit(client, auth_headers, patient_id, icv_mm3=1500)   # mm vs mm3
    assert response.status_code == 422
    assert "icv_mm3" in " ".join(response.json()["detail"])


def test_flat_image_upload_is_rejected_with_manual_entry_offer(client, auth_headers):
    patient_id = make_patient(client, auth_headers)
    response = client.post(
        f"/patients/{patient_id}/visits/scan", headers=auth_headers,
        params={"visit_date": "2024-03-01", "mmse": 27},
        files={"file": ("photo.png", b"\x89PNG\r\n\x1a\n", "image/png")},
    )
    assert response.status_code == 422
    assert "manually" in " ".join(response.json()["detail"]).lower()


def test_scan_upload_queues_an_extraction_job(client, auth_headers):
    patient_id = make_patient(client, auth_headers)
    response = client.post(
        f"/patients/{patient_id}/visits/scan", headers=auth_headers,
        params={"visit_date": "2024-03-01", "mmse": 26},
        files={"file": ("t1.nii.gz", b"not really a nifti", "application/gzip")},
    )
    assert response.status_code == 202, response.text
    body = response.json()
    assert body["status"] == "queued" and body["has_features"] is False
    assert body["scan_filename"] == "t1.nii.gz"


class StubScoring:
    """Stands in for ScoringService so the worker test does not depend on the joblib artifacts."""

    def __init__(self):
        self.calls = []

    def analyze(self, visit, baseline=None, previous=None):
        self.calls.append({"visit": visit, "baseline": baseline, "previous": previous})
        if baseline is None:          # mirrors the real service: no prior visit, no risk and no interval
            risk = {"available": False, "reason": "conversion risk needs a prior visit; this is the baseline visit"}
            interval = {"available": False, "reason": "interval progression needs a prior visit"}
        else:
            risk = {"available": True, "horizons_years": [1, 2, 3],
                    "probability": {"1": 0.12, "2": 0.24, "3": 0.35},
                    "display": {"1": "about 10%", "2": "about 25%", "3": "about 35%"}}
            interval = {"available": True, "probability": 0.30, "percent": 30.0, "threshold": 0.2664,
                        "decision": "progression likely in this interval", "interval_years": 1.0,
                        "definition": "stub interval classification", "explanation": {"available": False}}
        return {
            "model_versions": {"stage": "stub", "survival": "stub"},
            "icv": {"mm3": visit.icv_mm3 or 1_450_000.0, "source": "measured"},
            "stage": {"label": "MCI", "decision_rule": "argmax", "borderline": False, "second_choice": "Normal",
                      "probabilities": {"Normal": 0.2, "MCI": 0.6, "Alzheimer's-consistent": 0.2}},
            "risk": risk, "interval_progression": interval,
            "progression": None, "progression_vs_previous": None,
            "flags": [{"level": "info", "code": "stub", "message": "stub"}],
            "features": {},
        }


def test_worker_scores_a_manual_visit(client, db_session, session_factory, auth_headers, monkeypatch):
    patient_id = make_patient(client, auth_headers)
    visit_id = add_manual_visit(client, auth_headers, patient_id).json()["id"]

    stub = StubScoring()
    monkeypatch.setattr(tasks, "get_scoring_service", lambda: stub)

    job = tasks.claim_next_job(db_session)
    assert job is not None and job.kind == "analyze"
    tasks.run_job(db_session, job)

    detail = client.get(f"/visits/{visit_id}", headers=auth_headers).json()
    assert detail["status"] == "ready", detail
    assert detail["prediction"]["stage_label"] == "MCI"
    assert detail["prediction"]["risk"]["available"] is False       # baseline: no prior visit, no risk
    assert detail["prediction"]["interval_progression"]["available"] is False
    assert detail["prediction"]["icv_source"] == "measured"
    assert stub.calls[0]["baseline"] is None            # first visit: no progression

    # second visit reuses the first as baseline
    later_id = add_manual_visit(client, auth_headers, patient_id, visit_date="2025-03-01", mmse=25,
                                hippocampus_mm3=6600).json()["id"]
    job = tasks.claim_next_job(db_session)
    tasks.run_job(db_session, job)
    assert stub.calls[-1]["baseline"] is not None
    later = client.get(f"/visits/{later_id}", headers=auth_headers).json()
    assert later["status"] == "ready"
    assert later["prediction"]["risk"]["probability"]["3"] == 0.35
    assert later["prediction"]["interval_progression"]["available"] is True


def test_baseline_visit_reports_no_risk_or_interval_progression_through_the_real_service(
        client, db_session, auth_headers, monkeypatch):
    """The real ScoringService must return neither forward risk nor an interval judgement here."""
    from app.services import scoring as scoring_service

    cross_cols = ["Hippocampus_norm", "Ventricles_norm", "Entorhinal_norm", "MMSCORE", "AGE",
                  "PTGENDER_encoded", "PTEDUCAT"]
    surv_cols = ["Hippocampus_norm", "Ventricles_norm", "Entorhinal_norm", "MMSE", "AGE", "sex", "EDUC"]

    class TinyStage:
        feature_names_in_, classes_ = np.array(cross_cols), np.array([0, 1, 2])

        def predict_proba(self, X):
            return np.tile([0.2, 0.6, 0.2], (len(X), 1))

    class TinySurv:
        feature_names_in_ = np.array(surv_cols)

        def predict_survival_function(self, X):
            raise AssertionError("the baseline visit must not call the survival model")

    service = scoring_service.ScoringService(TinyStage(), TinySurv(), {}, {})
    monkeypatch.setattr(tasks, "get_scoring_service", lambda: service)

    patient_id = make_patient(client, auth_headers)
    visit_id = add_manual_visit(client, auth_headers, patient_id).json()["id"]
    tasks.run_job(db_session, tasks.claim_next_job(db_session))

    prediction = client.get(f"/visits/{visit_id}", headers=auth_headers).json()["prediction"]
    assert prediction["stage_label"] == "MCI"
    assert prediction["risk"]["available"] is False
    assert "needs a prior visit" in prediction["risk"]["reason"]
    assert prediction["interval_progression"]["available"] is False
    assert prediction["explanation"]["visit_kind"] == "baseline"
    assert prediction["review_status"] == "pending"


def test_worker_extraction_failure_marks_visit_failed_with_manual_offer(
        client, db_session, auth_headers, monkeypatch):
    patient_id = make_patient(client, auth_headers)
    visit_id = client.post(
        f"/patients/{patient_id}/visits/scan", headers=auth_headers,
        params={"visit_date": "2024-03-01", "mmse": 26},
        files={"file": ("t1.nii.gz", b"bad", "application/gzip")},
    ).json()["id"]

    def boom(*args, **kwargs):
        raise tasks.extraction_service.ExtractionError("FastSurfer exited with code 1")

    monkeypatch.setattr(tasks.extraction_service, "extract_volumes", boom)

    job = tasks.claim_next_job(db_session)
    assert job.kind == "extract"
    tasks.run_job(db_session, job)

    detail = client.get(f"/visits/{visit_id}", headers=auth_headers).json()
    assert detail["status"] == "failed"
    assert "manually" in detail["error"].lower()
    assert detail["prediction"] is None


def test_manual_visit_accepts_mask_volume_instead_of_icv(client, db_session, auth_headers, monkeypatch):
    patient_id = make_patient(client, auth_headers)
    response = add_manual_visit(client, auth_headers, patient_id, icv_mm3=None, mask_vol_mm3=1_500_000)
    assert response.status_code == 202, response.text

    stub = StubScoring()
    monkeypatch.setattr(tasks, "get_scoring_service", lambda: stub)
    tasks.run_job(db_session, tasks.claim_next_job(db_session))
    scored = stub.calls[0]["visit"]
    assert scored.icv_mm3 is None and scored.mask_vol_mm3 == 1_500_000


def test_manual_visit_requires_icv_or_mask_volume(client, auth_headers):
    patient_id = make_patient(client, auth_headers)
    response = add_manual_visit(client, auth_headers, patient_id, icv_mm3=None)
    assert response.status_code == 422
    assert "mask_vol_mm3" in " ".join(response.json()["detail"])


def test_real_scoring_estimates_icv_from_mask_volume(client, db_session, auth_headers):
    """No stub here: the shipped artifacts + icv_proxy_v1.json resolve ICV from MaskVol."""
    patient_id = make_patient(client, auth_headers)
    visit_id = add_manual_visit(client, auth_headers, patient_id, icv_mm3=None,
                                mask_vol_mm3=1_500_000).json()["id"]

    tasks.run_job(db_session, tasks.claim_next_job(db_session))
    detail = client.get(f"/visits/{visit_id}", headers=auth_headers).json()

    assert detail["status"] == "ready", detail
    assert detail["prediction"]["icv_source"] == "estimated_from_scan"
    assert detail["prediction"]["icv_mm3"] == pytest.approx(-172952.9 + 1.21161 * 1_500_000, rel=1e-6)
    assert any(f["code"] == "icv_estimated" for f in detail["prediction"]["flags"])


def test_scan_upload_over_the_size_cap_is_rejected(client, auth_headers):
    patient_id = make_patient(client, auth_headers)
    response = client.post(
        f"/patients/{patient_id}/visits/scan", headers=auth_headers,
        params={"visit_date": "2024-03-01", "mmse": 26},
        files={"file": ("big.zip", b"0" * 2_000_000, "application/zip")},
    )
    assert response.status_code == 413, response.text
    assert "limit" in response.json()["detail"]
    # refused before anything is stored or queued
    assert client.get(f"/patients/{patient_id}/visits", headers=auth_headers).json() == []


class _ChunkedUpload:
    """No declared size (chunked upload): the cap must be enforced on bytes actually read."""
    size = None

    def __init__(self, chunks):
        self._chunks = list(chunks)

    def read(self, _n):
        return self._chunks.pop(0) if self._chunks else b""


def test_streaming_cap_applies_without_content_length(tmp_path):
    with pytest.raises(UploadTooLarge):
        save_upload(_ChunkedUpload([b"a" * 600, b"b" * 600]), tmp_path / "scan.bin", 1000)
    assert not (tmp_path / "scan.bin").exists()          # partial file removed


def test_declared_size_over_the_cap_is_refused_before_reading(tmp_path):
    class _Declared:
        def read(self, _n):
            raise AssertionError("must not read an upload that already declared it is too large")

    with pytest.raises(UploadTooLarge):
        save_upload(_Declared(), tmp_path / "scan.bin", 1000, declared_size=5_000)


def test_lone_img_upload_is_rejected(client, auth_headers):
    patient_id = make_patient(client, auth_headers)
    response = client.post(
        f"/patients/{patient_id}/visits/scan", headers=auth_headers,
        params={"visit_date": "2024-03-01", "mmse": 26},
        files={"file": ("scan.img", b"\x00" * 256, "application/octet-stream")},
    )
    assert response.status_code == 422
    assert ".hdr" in " ".join(response.json()["detail"])


def test_lone_hdr_upload_is_rejected(client, auth_headers):
    """Symmetric with .img: the header alone carries no pixels and is refused at upload."""
    patient_id = make_patient(client, auth_headers)
    response = client.post(
        f"/patients/{patient_id}/visits/scan", headers=auth_headers,
        params={"visit_date": "2024-03-01", "mmse": 26},
        files={"file": ("scan.hdr", b"\x00" * 348, "application/octet-stream")},
    )
    assert response.status_code == 422
    assert ".img" in " ".join(response.json()["detail"])


def _upload_zip(client, headers, patient_id):
    return client.post(
        f"/patients/{patient_id}/visits/scan", headers=headers,
        params={"visit_date": "2024-03-01", "mmse": 26},
        files={"file": ("series.zip", b"PK\x05\x06" + b"\x00" * 18, "application/zip")},
    )


def test_successful_extraction_cleans_the_visit_work_dir(client, db_session, app_settings,
                                                        auth_headers, monkeypatch):
    patient_id = make_patient(client, auth_headers)
    visit_id = _upload_zip(client, auth_headers, patient_id).json()["id"]
    work_dir = app_settings.work_dir / f"visit_{visit_id}"

    def fake_extract(scan_path, subject_id, settings, work_dir_arg, overlay_dest=None):
        Path(work_dir_arg, "unzipped", "series").mkdir(parents=True, exist_ok=True)
        Path(work_dir_arg, "fastsurfer", "mri").mkdir(parents=True, exist_ok=True)
        return {"hippocampus_mm3": 7000.0, "ventricles_mm3": 40000.0, "entorhinal_mm3": 3000.0,
                "mask_vol_mm3": 1_500_000.0, "icv_mm3": None, "extraction_seconds": 1.0,
                "seg_file": "aparc.DKTatlas+aseg.deep.withCC.mgz", "subject_dir": str(Path(work_dir_arg, "fastsurfer"))}

    monkeypatch.setattr(tasks.extraction_service, "extract_volumes", fake_extract)
    job = tasks.claim_next_job(db_session)
    assert job.kind == "extract"
    tasks.run_job(db_session, job, app_settings)

    assert not work_dir.exists(), "unzipped DICOM / FastSurfer output should be removed"
    detail = client.get(f"/visits/{visit_id}", headers=auth_headers).json()
    assert detail["has_features"] is True and detail["features"]["volume_source"] == "fastsurfer"


def test_failed_extraction_also_cleans_the_visit_work_dir(client, db_session, app_settings,
                                                         auth_headers, monkeypatch):
    patient_id = make_patient(client, auth_headers)
    visit_id = _upload_zip(client, auth_headers, patient_id).json()["id"]
    work_dir = app_settings.work_dir / f"visit_{visit_id}"

    def boom(scan_path, subject_id, settings, work_dir_arg, overlay_dest=None):
        Path(work_dir_arg, "unzipped").mkdir(parents=True, exist_ok=True)
        raise tasks.extraction_service.ExtractionError("FastSurfer exited with code 1")

    monkeypatch.setattr(tasks.extraction_service, "extract_volumes", boom)
    tasks.run_job(db_session, tasks.claim_next_job(db_session), app_settings)

    assert not work_dir.exists()
    detail = client.get(f"/visits/{visit_id}", headers=auth_headers).json()
    assert detail["status"] == "failed" and "manually" in detail["error"].lower()


def test_prune_work_dirs_removes_only_stale_visit_dirs(app_settings):
    root = app_settings.work_dir
    stale, fresh, unrelated = root / "visit_1", root / "visit_2", root / "notes"
    for path in (stale, fresh, unrelated):
        path.mkdir(parents=True, exist_ok=True)
    old = time.time() - 72 * 3600
    os.utime(stale, (old, old))

    assert tasks.prune_work_dirs(app_settings, max_age_hours=48) == ["visit_1"]
    assert not stale.exists() and fresh.exists() and unrelated.exists()


def test_zip_with_lone_img_is_refused_by_the_worker(tmp_path):
    archive = tmp_path / "imgonly.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("session/scan.img", b"\x00" * 256)
    with pytest.raises(extraction_service.ExtractionError, match="without its .hdr"):
        extraction_service.prepare_volume(str(archive), str(tmp_path / "work"), _settings(tmp_path))


def test_zip_with_analyze_pair_is_converted_to_nifti(tmp_path):
    header = tmp_path / "scan.hdr"
    save(Nifti1Image(np.zeros((40, 40, 24), dtype=np.int16), np.eye(4)), header)
    pixels = tmp_path / "scan.img"
    assert pixels.exists(), "nibabel should write the .img half"

    archive = tmp_path / "pair.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(header, arcname="s/scan.hdr")
        zf.write(pixels, arcname="s/scan.img")

    prepared = extraction_service.prepare_volume(str(archive), str(tmp_path / "work"), _settings(tmp_path))
    assert prepared.endswith(".nii.gz") and load(prepared).shape == (40, 40, 24)


def test_zipped_series_is_accepted_and_queued(client, auth_headers):
    patient_id = make_patient(client, auth_headers)
    response = client.post(
        f"/patients/{patient_id}/visits/scan", headers=auth_headers,
        params={"visit_date": "2024-03-01", "mmse": 26},
        files={"file": ("series.zip", b"PK\x05\x06" + b"\x00" * 18, "application/zip")},
    )
    assert response.status_code == 202, response.text
    assert response.json()["scan_filename"] == "series.zip"
    assert response.json()["status"] == "queued"


def test_unsupported_volumetric_format_is_rejected_before_queueing(client, auth_headers):
    patient_id = make_patient(client, auth_headers)
    response = client.post(
        f"/patients/{patient_id}/visits/scan", headers=auth_headers,
        params={"visit_date": "2024-03-01", "mmse": 26},
        files={"file": ("scan.nrrd", b"NRRD0004", "application/octet-stream")},
    )
    assert response.status_code == 422
    assert "NIfTI" in " ".join(response.json()["detail"])


def test_format_registry_and_extraction_handlers_cannot_diverge():
    import validation as ml_validation
    assert set(ml_validation.SCAN_FORMATS.values()) == set(extraction_service.KIND_HANDLERS)


def _settings(tmp_path) -> Settings:
    return Settings(secret_key="test", upload_dir=tmp_path / "uploads", work_dir=tmp_path / "work")


def test_prepare_volume_unwraps_a_zipped_nifti(tmp_path):
    volume = tmp_path / "t1.nii"
    save(Nifti1Image(np.zeros((48, 48, 30), dtype=np.int16), np.eye(4)), volume)
    archive = tmp_path / "study.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(volume, arcname="session/t1.nii")

    prepared = extraction_service.prepare_volume(str(archive), str(tmp_path / "work"), _settings(tmp_path))
    assert load(prepared).shape == (48, 48, 30)


def test_prepare_volume_still_rejects_multi_volume_4d(tmp_path):
    volume = tmp_path / "fmri.nii.gz"
    save(Nifti1Image(np.zeros((32, 32, 20, 3), dtype=np.int16), np.eye(4)), volume)
    with pytest.raises(extraction_service.ExtractionError, match="3D T1 volume"):
        extraction_service.prepare_volume(str(volume), str(tmp_path / "work"), _settings(tmp_path))


def test_zip_slip_is_rejected(tmp_path):
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../escape.nii", b"x")
    with pytest.raises(extraction_service.ExtractionError, match="unsafe path"):
        extraction_service.prepare_volume(str(archive), str(tmp_path / "work"), _settings(tmp_path))


def test_dicom_file_reports_a_missing_dcm2niix(tmp_path, monkeypatch):
    slice_file = tmp_path / "slice.dcm"
    slice_file.write_bytes(b"\x00" * 128)

    def missing():
        raise extraction_service.ExtractionError("dcm2niix is not installed (or not on PATH)")

    monkeypatch.setattr(extraction_service, "dcm2niix_path", missing)
    with pytest.raises(extraction_service.ExtractionError, match="dcm2niix"):
        extraction_service.prepare_volume(str(slice_file), str(tmp_path / "work"), _settings(tmp_path))


def test_zipped_dicom_uses_dcm2niix(tmp_path, monkeypatch):
    archive = tmp_path / "dicom.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("series/IM0001.dcm", b"\x00" * 128)
    calls = {}

    def fake_from_dicom(dicom_dir, work_dir, settings):
        calls["dir"] = dicom_dir
        volume = tmp_path / "converted.nii.gz"
        save(Nifti1Image(np.zeros((40, 40, 24), dtype=np.int16), np.eye(4)), volume)
        return str(volume)

    monkeypatch.setattr(extraction_service, "_from_dicom", fake_from_dicom)
    prepared = extraction_service.prepare_volume(str(archive), str(tmp_path / "work"), _settings(tmp_path))
    assert calls["dir"].endswith("series") and load(prepared).shape == (40, 40, 24)


def test_review_requires_a_scored_visit(client, db_session, auth_headers, monkeypatch):
    patient_id = make_patient(client, auth_headers)
    visit_id = add_manual_visit(client, auth_headers, patient_id).json()["id"]

    early = client.post(f"/visits/{visit_id}/review", headers=auth_headers,
                        json={"decision": "agree", "notes": "looks right"})
    assert early.status_code == 409

    monkeypatch.setattr(tasks, "get_scoring_service", lambda: StubScoring())
    tasks.run_job(db_session, tasks.claim_next_job(db_session))

    assert client.get(f"/visits/{visit_id}", headers=auth_headers).json()["prediction"]["review_status"] == "pending"

    created = client.post(f"/visits/{visit_id}/review", headers=auth_headers,
                          json={"decision": "agree", "notes": "looks right"})
    assert created.status_code == 201 and created.json()["decision"] == "agree"
    assert len(client.get(f"/visits/{visit_id}/reviews", headers=auth_headers).json()) == 1
    assert client.get(f"/visits/{visit_id}", headers=auth_headers).json()["prediction"]["review_status"] == "approved"

    changed = client.post(f"/visits/{visit_id}/review", headers=auth_headers,
                          json={"decision": "disagree", "notes": "stage corrected to MCI"})
    assert changed.status_code == 201
    assert client.get(f"/visits/{visit_id}", headers=auth_headers).json()["prediction"]["review_status"] == "changed"


def test_get_overlay_404_when_no_overlay(client, auth_headers):
    patient_id = make_patient(client, auth_headers)
    visit_id = add_manual_visit(client, auth_headers, patient_id).json()["id"]

    res = client.get(f"/visits/{visit_id}/overlay", headers=auth_headers)
    assert res.status_code == 404
    assert "No ROI overlay available" in res.json()["detail"]


def test_get_overlay_404_when_visit_missing(client, auth_headers):
    res = client.get("/visits/999999/overlay", headers=auth_headers)
    assert res.status_code == 404


def test_get_overlay_success(client, db_session, auth_headers, tmp_path):
    patient_id = make_patient(client, auth_headers)
    visit_id = add_manual_visit(client, auth_headers, patient_id).json()["id"]

    # Manually attach an overlay file to test the endpoint
    overlay_file = tmp_path / "test_overlay.png"
    overlay_file.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)

    visit = db_session.get(Visit, visit_id)
    assert visit.features is not None
    visit.features.overlay_path = str(overlay_file)
    db_session.commit()

    res = client.get(f"/visits/{visit_id}/overlay", headers=auth_headers)
    assert res.status_code == 200
    assert "image/png" in res.headers["content-type"]
    assert res.content.startswith(b"\x89PNG")


def _extraction_result(work_dir, **overrides):
    """Minimal successful extract_volumes() payload, so overlay tests only state what they vary."""
    result = {
        "hippocampus_mm3": 6500.0,
        "ventricles_mm3": 35000.0,
        "entorhinal_mm3": 2800.0,
        "mask_vol_mm3": 1400000.0,
        "icv_mm3": None,
        "extraction_seconds": 12.5,
        "seg_file": "aparc.mgz",
        "subject_dir": work_dir,
        "overlay_path": None,
        "overlay_error": None,
    }
    result.update(overrides)
    return result


def test_worker_extraction_sets_overlay_path(client, db_session, auth_headers, tmp_path, monkeypatch):
    patient_id = make_patient(client, auth_headers)
    visit_id = _upload_zip(client, auth_headers, patient_id).json()["id"]

    dummy_png = tmp_path / "roi_overlay.png"
    dummy_png.write_bytes(b"\x89PNG" + b"\x00" * 50)

    def fake_extract(scan_path, subject_id, settings, work_dir, overlay_dest=None):
        return _extraction_result(work_dir, overlay_path=str(dummy_png))

    monkeypatch.setattr(extraction_service, "extract_volumes", fake_extract)
    tasks.run_job(db_session, tasks.claim_next_job(db_session))

    visit = db_session.get(Visit, visit_id)
    assert visit.features is not None
    assert visit.features.overlay_path == str(dummy_png)
    assert visit.features.overlay_error is None


def test_worker_records_overlay_failure_and_endpoint_explains_it(client, db_session, auth_headers, monkeypatch):
    patient_id = make_patient(client, auth_headers)
    visit_id = _upload_zip(client, auth_headers, patient_id).json()["id"]

    def fake_extract(scan_path, subject_id, settings, work_dir, overlay_dest=None):
        return _extraction_result(work_dir, overlay_error="RuntimeError: could not render overlay")

    monkeypatch.setattr(extraction_service, "extract_volumes", fake_extract)
    tasks.run_job(db_session, tasks.claim_next_job(db_session))

    visit = db_session.get(Visit, visit_id)
    assert visit.features is not None
    assert visit.features.overlay_path is None
    assert "could not render overlay" in visit.features.overlay_error

    res = client.get(f"/visits/{visit_id}/overlay", headers=auth_headers)
    assert res.status_code == 404
    assert "could not render overlay" in res.json()["detail"]

