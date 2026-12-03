"""SQLAlchemy models (01_PROJECT_STRUCTURE.md section 3).

Patient -> Visit -> VisitFeatures (with volume_source) -> Prediction -> Review,
plus a Postgres-backed Job table for the polling worker.

JSON columns are JSONB on PostgreSQL and plain JSON elsewhere, so the same
models work against a throwaway SQLite database in tests.
"""
from __future__ import annotations

import enum
from datetime import date, datetime

from sqlalchemy import (JSON, Boolean, Date, DateTime, Float, ForeignKey, Index, Integer, String, Text,
                        UniqueConstraint, func)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .base import Base

JSONType = JSON().with_variant(JSONB, "postgresql")


class VisitStatus(str, enum.Enum):
    queued = "queued"
    processing = "processing"
    ready = "ready"
    failed = "failed"


class JobStatus(str, enum.Enum):
    queued = "queued"
    processing = "processing"
    done = "done"
    failed = "failed"


class JobKind(str, enum.Enum):
    extract = "extract"     # scan -> volumes
    analyze = "analyze"     # volumes -> stage + risk + progression


class VolumeSource(str, enum.Enum):
    fastsurfer = "fastsurfer"
    manual = "manual"


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    full_name: Mapped[str] = mapped_column(String(200), default="")
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(20), default="clinician")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    reviews: Mapped[list["Review"]] = relationship(back_populates="clinician")


class Patient(Base):
    __tablename__ = "patients"

    id: Mapped[int] = mapped_column(primary_key=True)
    mrn: Mapped[str] = mapped_column(String(64), unique=True, index=True)   # medical record number
    first_name: Mapped[str] = mapped_column(String(120))
    last_name: Mapped[str] = mapped_column(String(120))
    date_of_birth: Mapped[date | None] = mapped_column(Date, nullable=True)
    sex: Mapped[str] = mapped_column(String(10))                            # Male | Female (model input)
    education_years: Mapped[float] = mapped_column(Float, default=0.0)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    visits: Mapped[list["Visit"]] = relationship(back_populates="patient", cascade="all, delete-orphan",
                                                 order_by="Visit.visit_date")


class Visit(Base):
    __tablename__ = "visits"
    __table_args__ = (UniqueConstraint("patient_id", "visit_date", name="uq_visit_patient_date"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id", ondelete="CASCADE"), index=True)
    visit_date: Mapped[date] = mapped_column(Date)
    mmse: Mapped[float | None] = mapped_column(Float, nullable=True)        # clinical input, required before scoring
    age_years: Mapped[float | None] = mapped_column(Float, nullable=True)   # only if the patient has no date_of_birth
    status: Mapped[str] = mapped_column(String(12), default=VisitStatus.queued.value, index=True)
    scan_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    scan_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    patient: Mapped[Patient] = relationship(back_populates="visits")
    features: Mapped["VisitFeatures | None"] = relationship(back_populates="visit", uselist=False,
                                                            cascade="all, delete-orphan")
    prediction: Mapped["Prediction | None"] = relationship(back_populates="visit", uselist=False,
                                                           cascade="all, delete-orphan")
    reviews: Mapped[list["Review"]] = relationship(back_populates="visit", cascade="all, delete-orphan")
    jobs: Mapped[list["Job"]] = relationship(back_populates="visit", cascade="all, delete-orphan")


class VisitFeatures(Base):
    __tablename__ = "visit_features"

    id: Mapped[int] = mapped_column(primary_key=True)
    visit_id: Mapped[int] = mapped_column(ForeignKey("visits.id", ondelete="CASCADE"), unique=True)
    volume_source: Mapped[str] = mapped_column(String(12), default=VolumeSource.manual.value)
    hippocampus_mm3: Mapped[float] = mapped_column(Float)
    ventricles_mm3: Mapped[float] = mapped_column(Float)
    entorhinal_mm3: Mapped[float] = mapped_column(Float)
    icv_mm3: Mapped[float | None] = mapped_column(Float, nullable=True)          # None -> estimated from the scan
    mask_vol_mm3: Mapped[float | None] = mapped_column(Float, nullable=True)     # FastSurfer MaskVol (ICV proxy input)
    mmse: Mapped[float] = mapped_column(Float)
    age_at_visit: Mapped[float] = mapped_column(Float)
    # ROI overlay PNG rendered from the same segmentation the volumes came from. NULL means the
    # visit has no scan (manual entry) or rendering failed — see overlay_error for the reason.
    overlay_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    overlay_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    extraction_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    visit: Mapped[Visit] = relationship(back_populates="features")


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(primary_key=True)
    visit_id: Mapped[int] = mapped_column(ForeignKey("visits.id", ondelete="CASCADE"), unique=True)
    stage_label: Mapped[str] = mapped_column(String(40))
    stage_probabilities: Mapped[dict] = mapped_column(JSONType)
    risk: Mapped[dict] = mapped_column(JSONType)
    # fusion v2's retrospective judgement of the interval that already elapsed (never a forecast)
    interval_progression: Mapped[dict | None] = mapped_column(JSONType, nullable=True)
    progression: Mapped[dict | None] = mapped_column(JSONType, nullable=True)
    explanation: Mapped[dict | None] = mapped_column(JSONType, nullable=True)  # per-visit SHAP/linear attributions
    flags: Mapped[list] = mapped_column(JSONType, default=list)
    # Human-in-the-loop: a prediction is provisional until a clinician reviews it.
    review_status: Mapped[str] = mapped_column(String(16), default="pending", server_default="pending")
    icv_mm3: Mapped[float | None] = mapped_column(Float, nullable=True)
    icv_source: Mapped[str | None] = mapped_column(String(60), nullable=True)
    model_versions: Mapped[dict] = mapped_column(JSONType, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    visit: Mapped[Visit] = relationship(back_populates="prediction")


class Review(Base):
    __tablename__ = "reviews"

    id: Mapped[int] = mapped_column(primary_key=True)
    visit_id: Mapped[int] = mapped_column(ForeignKey("visits.id", ondelete="CASCADE"), index=True)
    clinician_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    decision: Mapped[str] = mapped_column(String(20))     # agree | disagree | uncertain
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    visit: Mapped[Visit] = relationship(back_populates="reviews")
    clinician: Mapped[User | None] = relationship(back_populates="reviews")


class Job(Base):
    __tablename__ = "jobs"
    __table_args__ = (Index("ix_jobs_status_created", "status", "created_at"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    visit_id: Mapped[int | None] = mapped_column(ForeignKey("visits.id", ondelete="CASCADE"), nullable=True, index=True)
    kind: Mapped[str] = mapped_column(String(20))
    status: Mapped[str] = mapped_column(String(12), default=JobStatus.queued.value)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    visit: Mapped[Visit | None] = relationship(back_populates="jobs")
