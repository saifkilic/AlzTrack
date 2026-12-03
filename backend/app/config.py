"""Env-driven settings (01_PROJECT_STRUCTURE.md section 5).

Env var names are the upper-case field names, e.g. DATABASE_URL, MODEL_DIR,
EXTRACTION_TIMEOUT_SECONDS. Values in the repo-root .env are read as defaults.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(ROOT / ".env"), env_file_encoding="utf-8", extra="ignore")

    # database / api
    database_url: str = "postgresql+psycopg://alztrack:alztrack@localhost:5432/alztrack"
    secret_key: str = "change-me"
    environment: str = "development"
    token_ttl_hours: int = 12
    # comma-separated browser origins allowed to call the API (Vite dev server and its preview)
    cors_origins: str = ("http://127.0.0.1:5173,http://localhost:5173,"
                         "http://127.0.0.1:4173,http://localhost:4173")

    # model artifacts (paths relative to MODEL_DIR)
    model_dir: Path = ROOT / "ml" / "models"
    cross_sectional_model: str = "cross_sectional_adni_v3"
    survival_model: str = "survival_adni_v1"
    progression_reference: str = "progression_reference_v1"
    icv_proxy_path: Path = ROOT / "ml" / "icv_proxy_v1.json"
    model_valid_age_min: float = 50
    model_valid_age_max: float = 104

    # volume extraction
    upload_dir: Path = ROOT / "backend" / "data" / "uploads"
    work_dir: Path = ROOT / "backend" / "data" / "jobs"
    # Per-visit work dirs (unzipped DICOM, FastSurfer output) are deleted when a job
    # finishes; worker startup also prunes any older than this (crashed workers).
    work_dir_max_age_hours: int = 48
    # Hard cap on any request body, including a zipped DICOM series. Enforced by
    # middleware (declared Content-Length) and again while saving the file.
    max_upload_bytes: int = 512 * 1024 * 1024
    fastsurfer_home: str | None = None
    extraction_mode: str = "seg_only"
    extraction_use_gpu: bool = True
    extraction_timeout_seconds: int = 7200

    # worker
    job_poll_seconds: float = 2.0

    @property
    def cors_allow_origins(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
