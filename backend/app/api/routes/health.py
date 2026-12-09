"""
Health check route: GET /health — used by Docker HEALTHCHECK and uptime monitors.
"""
from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.ai.base_model import BaseEmbeddingModel
from app.api.dependencies import get_db, get_embedding_model_dependency, get_faiss_service_dependency
from app.core.config import settings
from app.schemas.product import HealthResponse
from app.services.faiss_service import FaissIndexService

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(
    db: Session = Depends(get_db),
    embedding_model: BaseEmbeddingModel = Depends(get_embedding_model_dependency),
    faiss_service: FaissIndexService = Depends(get_faiss_service_dependency),
):
    """
    Report app/database/model/index health. Always returns 200 (even if
    a sub-component is unhealthy) so the response body can be inspected;
    Docker's HEALTHCHECK curl command treats any 2xx as healthy, which
    is intentional — a degraded-but-responsive app is still worth
    routing traffic to rather than being killed outright.
    """
    database_connected = True
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        database_connected = False

    return HealthResponse(
        status="ok" if database_connected else "degraded",
        app_name=settings.app_name,
        app_env=settings.app_env,
        model_loaded=embedding_model.is_loaded(),
        faiss_index_loaded=faiss_service.is_loaded(),
        database_connected=database_connected,
    )
