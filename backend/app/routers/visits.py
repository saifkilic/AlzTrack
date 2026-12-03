"""Visit endpoints: manual volume entry or scan upload -> job queue -> scored visit."""
from __future__ import annotations

import os
from datetime import date

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from ..config import Settings, get_settings
from ..db.models import JobKind, Patient, User, Visit, VisitFeatures, VisitStatus, VolumeSource
from ..db.session import get_session
from ..schemas.visits import JobOut, ManualVolumes, VisitDetail, VisitOut
from ..services import validation as ml_validation
from ..services.uploads import UploadTooLarge, save_upload
from ..worker.tasks import enqueue
from .auth import get_current_user

router = APIRouter(tags=["visits"])


def _patient_or_404(session: Session, patient_id: int) -> Patient:
    patient = session.get(Patient, patient_id)
    if patient is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "patient not found")
    return patient


def _visit_or_404(session: Session, visit_id: int) -> Visit:
    visit = session.scalars(
        select(Visit).where(Visit.id == visit_id)
        .options(selectinload(Visit.features), selectinload(Visit.prediction), selectinload(Visit.reviews))
    ).first()
    if visit is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "visit not found")
    return visit


def _out(visit: Visit) -> VisitOut:
    return VisitOut.model_validate(visit).model_copy(update={"has_features": visit.features is not None})


def _age(patient: Patient, visit_date: date, given: float | None) -> float:
    """Age at the visit. Falls back to an explicit age only when the patient has no date of birth."""
    if patient.date_of_birth:
        return round((visit_date - patient.date_of_birth).days / 365.25, 2)
    if given is None:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY,
                            "patient has no date_of_birth: supply age_years on the visit")
    return float(given)


@router.post("/patients/{patient_id}/visits", response_model=VisitOut, status_code=status.HTTP_202_ACCEPTED)
def create_manual_visit(patient_id: int, payload: ManualVolumes, session: Session = Depends(get_session),
                        _: User = Depends(get_current_user)) -> VisitOut:
    """Manual volume entry / CSV-derived volumes: skips extraction entirely (volume_source = manual)."""
    patient = _patient_or_404(session, patient_id)
    age = _age(patient, payload.visit_date, payload.age_years)

    checked = ml_validation.validate_visit_inputs({
        "hippocampus_mm3": payload.hippocampus_mm3, "ventricles_mm3": payload.ventricles_mm3,
        "entorhinal_mm3": payload.entorhinal_mm3, "icv_mm3": payload.icv_mm3,
        "mask_vol_mm3": payload.mask_vol_mm3,
        "mmse": payload.mmse, "age": age, "sex": patient.sex, "education_years": patient.education_years,
        "volume_source": VolumeSource.manual.value,
    })
    if not checked.ok:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, detail=checked.errors)

    features = VisitFeatures(
        volume_source=VolumeSource.manual.value, hippocampus_mm3=payload.hippocampus_mm3,
        ventricles_mm3=payload.ventricles_mm3, entorhinal_mm3=payload.entorhinal_mm3,
        icv_mm3=payload.icv_mm3, mask_vol_mm3=payload.mask_vol_mm3, mmse=payload.mmse, age_at_visit=age,
    )
    visit = Visit(patient_id=patient.id, visit_date=payload.visit_date, mmse=payload.mmse, age_years=age,
                  status=VisitStatus.queued.value, features=features)
    session.add(visit)
    session.flush()
    enqueue(session, visit, JobKind.analyze)
    session.commit()
    session.refresh(visit)
    return _out(visit)


@router.post("/patients/{patient_id}/visits/scan", response_model=VisitOut, status_code=status.HTTP_202_ACCEPTED)
def upload_scan(patient_id: int, file: UploadFile = File(...), visit_date: date = Query(...),
                mmse: float = Query(..., ge=0, le=30), age_years: float | None = Query(default=None),
                session: Session = Depends(get_session), _: User = Depends(get_current_user),
                settings: Settings = Depends(get_settings)) -> VisitOut:
    """Volumetric scan upload: validated, stored, then queued for extraction in the worker."""
    patient = _patient_or_404(session, patient_id)
    age = _age(patient, visit_date, age_years)

    filename = os.path.basename(file.filename or "")
    checked = ml_validation.validate_scan_path(filename)
    if not checked.ok:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, detail=checked.errors)

    visit = Visit(patient_id=patient.id, visit_date=visit_date, mmse=mmse, age_years=age,
                  status=VisitStatus.queued.value, scan_filename=filename)
    session.add(visit)
    session.flush()

    target_dir = settings.upload_dir / f"visit_{visit.id}"
    target_path = target_dir / filename
    try:
        save_upload(file.file, target_path, settings.max_upload_bytes, declared_size=file.size)
    except UploadTooLarge as exc:
        session.rollback()                       # no visit, no job
        _remove_quietly(target_dir)
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, str(exc))
    visit.scan_path = str(target_path)

    enqueue(session, visit, JobKind.extract)
    session.commit()
    session.refresh(visit)
    return _out(visit)


def _remove_quietly(path) -> None:
    try:
        for child in path.iterdir():
            child.unlink(missing_ok=True)
        path.rmdir()
    except OSError:
        pass                                  # best effort: a leftover empty dir is harmless


@router.get("/patients/{patient_id}/visits", response_model=list[VisitOut])
def list_visits(patient_id: int, session: Session = Depends(get_session),
                _: User = Depends(get_current_user)) -> list[VisitOut]:
    _patient_or_404(session, patient_id)
    visits = session.scalars(select(Visit).where(Visit.patient_id == patient_id).order_by(Visit.visit_date)).all()
    return [_out(v) for v in visits]


@router.get("/visits/{visit_id}", response_model=VisitDetail)
def get_visit(visit_id: int, session: Session = Depends(get_session),
              _: User = Depends(get_current_user)) -> VisitDetail:
    visit = _visit_or_404(session, visit_id)
    return VisitDetail.model_validate(visit).model_copy(update={"has_features": visit.features is not None})


@router.post("/visits/{visit_id}/analyze", response_model=VisitOut, status_code=status.HTTP_202_ACCEPTED)
def reanalyze(visit_id: int, session: Session = Depends(get_session),
              _: User = Depends(get_current_user)) -> VisitOut:
    visit = _visit_or_404(session, visit_id)
    if visit.features is None:
        raise HTTPException(status.HTTP_409_CONFLICT,
                            "visit has no volumes yet; wait for extraction or enter volumes manually")
    visit.status = VisitStatus.queued.value
    visit.error = None
    enqueue(session, visit, JobKind.analyze)
    session.commit()
    session.refresh(visit)
    return _out(visit)


@router.get("/jobs/{job_id}", response_model=JobOut)
def get_job(job_id: int, session: Session = Depends(get_session),
            _: User = Depends(get_current_user)) -> JobOut:
    from ..db.models import Job
    job = session.get(Job, job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "job not found")
    return JobOut.model_validate(job)


@router.get("/visits/{visit_id}/overlay")
def get_visit_overlay(visit_id: int, session: Session = Depends(get_session),
                      _: User = Depends(get_current_user)) -> FileResponse:
    """Return the generated ROI segmentation overlay PNG image for this visit."""
    visit = _visit_or_404(session, visit_id)
    features = visit.features
    if features is None or not features.overlay_path:
        detail = ("No ROI overlay available for this visit. Overlays are generated automatically "
                  "for volumetric scan uploads; manual volume entries do not have an overlay.")
        if features is not None and features.overlay_error:
            detail += f" Overlay generation failed: {features.overlay_error}"
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail)
    if not os.path.exists(visit.features.overlay_path):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Overlay image file was not found on disk")
    return FileResponse(
        visit.features.overlay_path,
        media_type="image/png",
        filename=f"visit_{visit_id}_roi_overlay.png",
    )
