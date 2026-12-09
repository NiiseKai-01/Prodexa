"""
Category metadata routes.

Categories are data-driven: products may use any category slug, and this
registry is optional metadata for UIs/clients. Nothing here influences
embedding generation or FAISS retrieval.
"""
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.dependencies import get_db
from app.schemas.product import CategoryCreate, CategoryListResponse, CategoryResponse
from app.services import category_service

router = APIRouter(prefix="/categories", tags=["categories"])


@router.get("", response_model=CategoryListResponse)
def list_categories(
    active_only: bool = Query(default=True),
    db: Session = Depends(get_db),
):
    """List known category metadata records."""
    categories = category_service.list_categories(db, active_only=active_only)
    return CategoryListResponse(
        total=len(categories),
        items=[CategoryResponse.model_validate(category) for category in categories],
    )


@router.post("", response_model=CategoryResponse, status_code=201)
def upsert_category(payload: CategoryCreate, db: Session = Depends(get_db)):
    """Create or update category metadata (display name, hierarchy, attribute hints)."""
    category = category_service.upsert_category(db, data=payload.model_dump())
    return CategoryResponse.model_validate(category)
