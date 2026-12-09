"""
Shared FastAPI dependencies.

Centralizes how routes obtain the DB session, embedding model, FAISS
service, and storage backend, so route handlers stay thin and testable
(dependencies can be overridden in tests via app.dependency_overrides).
"""
from typing import Generator

from sqlalchemy.orm import Session

from app.ai.base_model import BaseEmbeddingModel
from app.ai.model_factory import get_active_embedding_model
from app.database.session import get_db as _get_db
from app.services.faiss_service import FaissIndexService, get_faiss_service
from app.storage.base_storage import BaseStorageBackend
from app.storage.storage_factory import get_storage_backend


def get_db() -> Generator[Session, None, None]:
    """Re-exported for a single, consistent import path across routes."""
    yield from _get_db()


def get_embedding_model_dependency() -> BaseEmbeddingModel:
    """FastAPI dependency providing the process-wide embedding model."""
    return get_active_embedding_model()


def get_faiss_service_dependency() -> FaissIndexService:
    """FastAPI dependency providing the process-wide FAISS index service."""
    return get_faiss_service()


def get_storage_dependency() -> BaseStorageBackend:
    """FastAPI dependency providing the process-wide storage backend."""
    return get_storage_backend()
