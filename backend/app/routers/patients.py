from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db.models import Patient, User
from ..db.session import get_session
from ..schemas.patients import PatientCreate, PatientOut
from ..services.validation import normalize_sex
from .auth import get_current_user

router = APIRouter(prefix="/patients", tags=["patients"])


@router.post("", response_model=PatientOut, status_code=status.HTTP_201_CREATED)
def create_patient(payload: PatientCreate, session: Session = Depends(get_session),
                   user: User = Depends(get_current_user)) -> Patient:
    if session.scalar(select(Patient).where(Patient.mrn == payload.mrn)):
        raise HTTPException(status.HTTP_409_CONFLICT, "a patient with this MRN already exists")
    try:
        sex = normalize_sex(payload.sex)
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc))
    patient = Patient(**payload.model_dump(exclude={"sex"}), sex=sex, created_by=user.id)
    session.add(patient)
    session.commit()
    session.refresh(patient)
    return patient


@router.get("", response_model=list[PatientOut])
def list_patients(session: Session = Depends(get_session), _: User = Depends(get_current_user)) -> list[Patient]:
    return list(session.scalars(select(Patient).order_by(Patient.last_name, Patient.first_name)).all())


@router.get("/{patient_id}", response_model=PatientOut)
def get_patient(patient_id: int, session: Session = Depends(get_session),
                _: User = Depends(get_current_user)) -> Patient:
    patient = session.get(Patient, patient_id)
    if patient is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "patient not found")
    return patient
