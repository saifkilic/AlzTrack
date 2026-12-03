"""Job table + task bodies.

Claim pattern is `SELECT ... FOR UPDATE SKIP LOCKED` on PostgreSQL (several
workers can run safely); SQLite falls back to a plain select for tests.
"""
from __future__ import annotations

import shutil
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from ..config import Settings, get_settings
from ..db.models import (Job, JobKind, JobStatus, Patient, Prediction, Visit, VisitFeatures,
                         VisitStatus, VolumeSource)
from ..services import extraction as extraction_service
from ..services.scoring import InputValidationError, SchemaMismatchError, ScoringService, VisitInput

MANUAL_ENTRY_OFFER = "Extraction failed — you can enter the volumes manually instead."


@lru_cache
def get_scoring_service() -> ScoringService:
    settings = get_settings()
    return ScoringService.from_dir(
        str(settings.model_dir),
        cross_model=settings.cross_sectional_model,
        surv_model=settings.survival_model,
        reference=settings.progression_reference,
        icv_proxy_path=str(settings.icv_proxy_path),
        age_min=settings.model_valid_age_min,
        age_max=settings.model_valid_age_max,
    )


def visit_work_dir(settings, visit_id: int) -> Path:
    return Path(settings.work_dir) / f"visit_{visit_id}"


def cleanup_work_dir(visit_id: int, settings=None) -> None:
    """Remove the per-visit work directory (unzipped DICOM, caches, FastSurfer output).

    Called when a job finishes, success or failure. The volumes have already been
    copied into the database, so nothing in this directory is needed afterwards.
    """
    shutil.rmtree(visit_work_dir(settings or get_settings(), visit_id), ignore_errors=True)


def prune_work_dirs(settings=None, max_age_hours: int | None = None) -> list[str]:
    """Delete per-visit work directories left behind by a crashed or killed worker."""
    settings = settings or get_settings()
    root = Path(settings.work_dir)
    if not root.exists():
        return []
    limit = time.time() - (max_age_hours if max_age_hours is not None else settings.work_dir_max_age_hours) * 3600
    removed = []
    for child in root.iterdir():
        if not child.is_dir() or not child.name.startswith("visit_"):
            continue
        try:
            if child.stat().st_mtime < limit:
                shutil.rmtree(child, ignore_errors=True)
                removed.append(child.name)
        except OSError:
            continue
    return removed


def enqueue(session: Session, visit: Visit, kind: JobKind) -> Job:
    job = Job(visit_id=visit.id, kind=kind.value)
    session.add(job)
    session.flush()
    return job


def claim_next_job(session: Session) -> Job | None:
    stmt = (select(Job).where(Job.status == JobStatus.queued.value)
            .order_by(Job.created_at, Job.id))
    if session.get_bind().dialect.name == "postgresql":
        stmt = stmt.with_for_update(skip_locked=True)
    job = session.scalars(stmt).first()
    if job is None:
        return None
    job.status = JobStatus.processing.value
    job.attempts += 1
    job.started_at = datetime.now(timezone.utc)
    session.commit()
    return job


def _failed(session: Session, job_id: int, message: str, settings: Settings) -> None:
    session.rollback()
    job = session.get(Job, job_id)
    if job is None:
        return
    job.status = JobStatus.failed.value
    job.error = message
    job.finished_at = datetime.now(timezone.utc)
    visit = session.get(Visit, job.visit_id) if job.visit_id else None
    if visit is not None:
        visit.status = VisitStatus.failed.value
        visit.error = message
    session.commit()
    if job.visit_id is not None:
        cleanup_work_dir(job.visit_id, settings)


def run_job(session: Session, job: Job, settings: Settings | None = None) -> None:
    """Run one claimed job. Never raises: a failure is recorded on the job and the visit."""
    settings = settings or get_settings()
    job_id, visit_id, kind = job.id, job.visit_id, job.kind
    try:
        if kind == JobKind.extract.value:
            _run_extraction(session, visit_id, settings)
            session.commit()
            visit = session.get(Visit, visit_id)
            enqueue(session, visit, JobKind.analyze)      # analysis follows extraction automatically
        elif kind == JobKind.analyze.value:
            _run_analysis(session, visit_id)
        else:
            raise ValueError(f"unknown job kind {kind!r}")
        job = session.get(Job, job_id)
        job.status = JobStatus.done.value
        job.finished_at = datetime.now(timezone.utc)
        session.commit()
        if kind == JobKind.extract.value:
            # volumes are stored now; unzipped DICOM and FastSurfer output are no longer needed
            cleanup_work_dir(visit_id, settings)
    except (InputValidationError, SchemaMismatchError) as exc:
        details = getattr(exc, "result", None)
        reasons = "; ".join(details.errors) if details is not None else str(exc)
        _failed(session, job_id, f"{type(exc).__name__}: {reasons}", settings)
    except extraction_service.ExtractionError as exc:
        _failed(session, job_id, f"ExtractionError: {exc} {MANUAL_ENTRY_OFFER}", settings)
    except Exception as exc:                              # noqa: BLE001 - recorded, not swallowed
        _failed(session, job_id, f"{type(exc).__name__}: {exc}", settings)


def _run_extraction(session: Session, visit_id: int, settings: Settings) -> None:
    visit = session.get(Visit, visit_id)
    if visit is None:
        raise ValueError(f"visit {visit_id} no longer exists")
    if not visit.scan_path:
        raise extraction_service.ExtractionError("visit has no scan file")
    visit.status = VisitStatus.processing.value

    overlay_dest = str(settings.upload_dir / f"visit_{visit.id}" / "roi_overlay.png")
    result = extraction_service.extract_volumes(
        visit.scan_path, f"visit{visit.id}", settings, str(visit_work_dir(settings, visit.id)),
        overlay_dest=overlay_dest,
    )

    features = visit.features or VisitFeatures(visit_id=visit.id)
    features.volume_source = VolumeSource.fastsurfer.value
    features.hippocampus_mm3 = result["hippocampus_mm3"]
    features.ventricles_mm3 = result["ventricles_mm3"]
    features.entorhinal_mm3 = result["entorhinal_mm3"]
    features.icv_mm3 = result["icv_mm3"]                  # None -> estimated from MaskVol at scoring time
    features.mask_vol_mm3 = result["mask_vol_mm3"]
    features.mmse = visit.mmse
    features.age_at_visit = visit.age_years
    features.extraction_seconds = result["extraction_seconds"]
    features.overlay_path = result.get("overlay_path")
    features.overlay_error = result.get("overlay_error")   # reason kept when rendering fails
    visit.features = features
    session.flush()


def _visit_input(features: VisitFeatures, patient: Patient, visit: Visit) -> VisitInput:
    return VisitInput(
        hippocampus_mm3=features.hippocampus_mm3,
        ventricles_mm3=features.ventricles_mm3,
        entorhinal_mm3=features.entorhinal_mm3,
        mmse=features.mmse,
        age=features.age_at_visit,
        sex=patient.sex,
        education_years=patient.education_years,
        icv_mm3=features.icv_mm3,
        mask_vol_mm3=features.mask_vol_mm3,
        visit_date=visit.visit_date,
        volume_source=features.volume_source,
    )


def _earlier_ready_visits(session: Session, visit: Visit) -> list[Visit]:
    stmt = (select(Visit)
            .where(Visit.patient_id == visit.patient_id, Visit.id != visit.id,
                   Visit.status == VisitStatus.ready.value, Visit.visit_date <= visit.visit_date)
            .order_by(Visit.visit_date)
            .options(joinedload(Visit.features), joinedload(Visit.patient)))
    return [v for v in session.scalars(stmt).all() if v.features is not None]


def _run_analysis(session: Session, visit_id: int) -> None:
    visit = session.get(Visit, visit_id)
    if visit is None:
        raise ValueError(f"visit {visit_id} no longer exists")
    if visit.features is None:
        raise ValueError("visit has no volumes to score (extraction may not have run)")
    if visit.features.mmse is None:
        raise ValueError("visit has no MMSE")

    history = _earlier_ready_visits(session, visit)
    baseline = _visit_input(history[0].features, visit.patient, history[0]) if history else None
    previous = _visit_input(history[-1].features, visit.patient, history[-1]) if history else None

    result = get_scoring_service().analyze(_visit_input(visit.features, visit.patient, visit),
                                           baseline=baseline, previous=previous)

    prediction = visit.prediction or Prediction(visit_id=visit.id)
    prediction.stage_label = result["stage"]["label"]
    prediction.stage_probabilities = result["stage"]["probabilities"]
    prediction.risk = result["risk"]
    prediction.interval_progression = result.get("interval_progression")
    prediction.progression = result.get("progression")
    prediction.explanation = result.get("explanation")
    prediction.flags = result.get("flags", [])
    prediction.review_status = "pending"      # re-analysis invalidates an earlier review
    prediction.icv_mm3 = (result.get("icv") or {}).get("mm3")
    prediction.icv_source = (result.get("icv") or {}).get("source")
    prediction.model_versions = result.get("model_versions", {})
    visit.prediction = prediction
    visit.status = VisitStatus.ready.value
    visit.error = None
    session.flush()
