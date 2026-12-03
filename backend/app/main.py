"""FastAPI app entrypoint.

Run from backend/:  uvicorn app.main:app --reload
Schema changes go through Alembic:  alembic upgrade head
"""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import Settings, get_settings
from .middleware import MaxBodySizeMiddleware
from .routers import auth, patients, reviews, visits


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(
        title="AlzTrack API",
        version="0.1.0",
        description="Upload a volumetric T1 scan or volumes, score the stage and conversion risk, review the result.",
    )
    # outermost: answer preflights and add the CORS headers even to error responses
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_allow_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(MaxBodySizeMiddleware, max_bytes=settings.max_upload_bytes)
    # keep handlers and middleware on the same Settings object (tests pass their own)
    app.dependency_overrides[get_settings] = lambda: settings

    app.include_router(auth.router)
    app.include_router(patients.router)
    app.include_router(visits.router)
    app.include_router(reviews.router)

    @app.get("/health", tags=["health"])
    def health() -> dict:
        return {"status": "ok", "environment": settings.environment}

    return app


app = create_app()
