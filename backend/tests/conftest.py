"""Test fixtures: throwaway SQLite database, app with the DB dependency overridden."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))                              # so `import app.services.scoring` works
sys.path.insert(0, str(ROOT / "ml" / "src"))                           # progression/validation/features for the tests
os.environ.setdefault("ML_SRC_PATH", str(ROOT / "ml" / "src"))

from app.config import Settings                                        # noqa: E402
from app.db.base import Base                                            # noqa: E402
from app.db import models                                              # noqa: E402,F401  (register tables)


@pytest.fixture()
def engine(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture()
def session_factory(engine):
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


@pytest.fixture()
def db_session(session_factory):
    with session_factory() as session:
        yield session


@pytest.fixture()
def app_settings(tmp_path):
    # 1 MB cap so the upload-limit tests do not have to send 512 MB
    return Settings(secret_key="test", max_upload_bytes=1_000_000,
                    upload_dir=tmp_path / "uploads", work_dir=tmp_path / "jobs")


@pytest.fixture()
def client(session_factory, app_settings):
    from app.db.session import get_session
    from app.main import create_app

    application = create_app(app_settings)

    def override_session():
        session = session_factory()
        try:
            yield session
        finally:
            session.close()

    application.dependency_overrides[get_session] = override_session
    with TestClient(application) as test_client:
        yield test_client
    application.dependency_overrides.clear()


@pytest.fixture()
def auth_headers(client):
    client.post("/auth/register", json={"email": "doc@example.com", "password": "secret123", "full_name": "Dr A"})
    response = client.post("/auth/login", json={"email": "doc@example.com", "password": "secret123"})
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}
