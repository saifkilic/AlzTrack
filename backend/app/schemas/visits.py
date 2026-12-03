from __future__ import annotations

from datetime import date, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ManualVolumes(BaseModel):
    """Manual volume entry: skips extraction, goes straight to scoring (volume_source = manual)."""

    visit_date: date
    mmse: float = Field(ge=0, le=30)
    hippocampus_mm3: float = Field(gt=0)
    ventricles_mm3: float = Field(gt=0)
    entorhinal_mm3: float = Field(gt=0)
    icv_mm3: float | None = Field(default=None, gt=0)
    mask_vol_mm3: float | None = Field(default=None, gt=0)     # only used when icv_mm3 is missing
    age_years: float | None = Field(default=None, ge=0, le=130)  # only when the patient has no date_of_birth


class VisitFeaturesOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    volume_source: str
    hippocampus_mm3: float
    ventricles_mm3: float
    entorhinal_mm3: float
    icv_mm3: float | None
    mask_vol_mm3: float | None
    mmse: float
    age_at_visit: float
    overlay_path: str | None
    overlay_error: str | None
    extraction_seconds: float | None


class PredictionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    stage_label: str
    stage_probabilities: dict[str, float]
    risk: dict[str, Any]
    interval_progression: dict[str, Any] | None
    progression: dict[str, Any] | None
    explanation: dict[str, Any] | None
    review_status: str
    flags: list[Any]
    icv_mm3: float | None
    icv_source: str | None
    model_versions: dict[str, Any]
    created_at: datetime


class ReviewOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    visit_id: int
    clinician_id: int | None
    decision: str
    notes: str | None
    created_at: datetime


class VisitOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    patient_id: int
    visit_date: date
    status: str
    error: str | None
    scan_filename: str | None
    created_at: datetime
    has_features: bool = False


class VisitDetail(VisitOut):
    features: VisitFeaturesOut | None = None
    prediction: PredictionOut | None = None
    reviews: list[ReviewOut] = []


class JobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    visit_id: int | None
    kind: str
    status: str
    attempts: int
    error: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
