"""
Test configuration for Prodexa.

Environment variables are set *before* importing the application so the
global engine, storage backend, FAISS path and embedding factory all use
an isolated temporary directory and the deterministic mock model.
"""
import os
import shutil
import tempfile

import pytest

TEST_ROOT = tempfile.mkdtemp(prefix="prodexa-tests-")
UPLOAD_DIR = os.path.join(TEST_ROOT, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

os.environ["APP_ENV"] = "test"
os.environ["DATABASE_URL"] = f"sqlite:///{TEST_ROOT}/prodexa-test.db"
os.environ["UPLOAD_DIR"] = UPLOAD_DIR
os.environ["FAISS_INDEX_PATH"] = os.path.join(TEST_ROOT, "faiss.index")
os.environ["FAISS_MAPPING_PATH"] = os.path.join(TEST_ROOT, "faiss_mapping.json")
os.environ["RATE_LIMIT_PER_MINUTE"] = "100000"
os.environ["SEED_DEFAULT_CATEGORIES"] = "true"

from fastapi.testclient import TestClient  # noqa: E402

from app.database import models  # noqa: E402,F401  (register metadata)
from app.database.session import Base, SessionLocal, engine  # noqa: E402
from app.main import app  # noqa: E402
from app.services.category_service import seed_default_categories  # noqa: E402
from app.services.faiss_mapping_service import reset_id_counter_cache  # noqa: E402
from app.services.faiss_service import get_faiss_service  # noqa: E402


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def clean_state(client):
    """Give every test an empty database, index and upload directory."""
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)

    for name in os.listdir(UPLOAD_DIR):
        path = os.path.join(UPLOAD_DIR, name)
        if os.path.isdir(path):
            shutil.rmtree(path)
        else:
            os.remove(path)

    faiss_service = get_faiss_service()
    faiss_service.reset()
    faiss_service.save()
    reset_id_counter_cache()

    with SessionLocal() as db:
        seed_default_categories(db)

    yield


@pytest.fixture
def db_session():
    with SessionLocal() as db:
        yield db
