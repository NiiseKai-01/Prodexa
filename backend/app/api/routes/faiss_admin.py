"""
FAISS admin routes: rebuild the index from Postgres, check sync status.
"""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.dependencies import get_db, get_faiss_service_dependency
from app.schemas.product import FaissRebuildResponse, FaissStatusResponse
from app.services.faiss_rebuild_service import get_faiss_status, rebuild_faiss_index
from app.services.faiss_service import FaissIndexService

router = APIRouter(prefix="/faiss", tags=["faiss-admin"])


@router.post("/rebuild", response_model=FaissRebuildResponse)
def rebuild_index(
    db: Session = Depends(get_db),
    faiss_service: FaissIndexService = Depends(get_faiss_service_dependency),
):
    """
    Fully regenerate the FAISS index and ID mapping from the
    `product_images` table in the relational database. Use this if the
    index is lost, corrupted, or has drifted out of sync (see
    GET /faiss/status).

    Note: on large catalogues (10k+ images) this can take a while since
    it's a synchronous request. Consider moving this behind a background
    task (Celery is already wired into docker-compose) if rebuild time
    becomes a problem in practice.
    """
    result = rebuild_faiss_index(db, faiss_service=faiss_service)
    return FaissRebuildResponse(
        status=result["status"],
        total_vectors_indexed=result["total_vectors_indexed"],
        index_type="IndexIDMap(IndexFlatIP)",
        embedding_dimension=faiss_service.dimension,
        duration_seconds=result["duration_seconds"],
    )


@router.get("/status", response_model=FaissStatusResponse)
def faiss_status(
    db: Session = Depends(get_db),
    faiss_service: FaissIndexService = Depends(get_faiss_service_dependency),
):
    """Report whether the FAISS index and Postgres are in sync."""
    status = get_faiss_status(db, faiss_service=faiss_service)
    return FaissStatusResponse(**status)
