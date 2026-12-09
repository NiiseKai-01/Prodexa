"""
Recognition routes.

* ``POST /recognition/search``  — visual similarity search across the
  whole catalogue (optionally restricted by category/attributes).
* ``POST /recognition/identify`` — honest best-match identification:
  reports a single candidate but only marks it ``identified`` when the
  similarity meets the threshold. It never claims exact SKU recognition.
"""
import json

from fastapi import APIRouter, Depends, File, Query, UploadFile
from sqlalchemy.orm import Session

from app.ai.base_model import BaseEmbeddingModel
from app.ai.preprocessing import load_image_from_bytes, validate_image_dimensions
from app.api.dependencies import get_db, get_embedding_model_dependency, get_faiss_service_dependency
from app.api.upload_validation import read_and_validate_upload
from app.core.config import settings
from app.core.exceptions import ProdexaAppException
from app.schemas.product import (
    IdentificationResponse,
    ProductMatch,
    ProductResponse,
    RecognitionResponse,
)
from app.services.faiss_service import FaissIndexService
from app.services.recognition_service import identify_product, search_similar_products

router = APIRouter(prefix="/recognition", tags=["recognition"])


def _parse_attribute_filters(raw: str | None) -> dict:
    if raw is None or raw.strip() == "":
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ProdexaAppException(
            f"'attributes' filter must be valid JSON: {exc}", status_code=400
        ) from exc
    if not isinstance(parsed, dict):
        raise ProdexaAppException("'attributes' filter must be a JSON object.", status_code=400)
    return parsed


async def _load_query_image(image: UploadFile):
    image_bytes = await read_and_validate_upload(image)
    pil_image = load_image_from_bytes(image_bytes)
    validate_image_dimensions(pil_image)
    return pil_image


def _clamp_score(score: float) -> float:
    return min(1.0, max(-1.0, score))


@router.post("/search", response_model=RecognitionResponse)
async def recognition_search(
    image: UploadFile = File(...),
    top_k: int = Query(default=None, ge=1, le=50),
    similarity_threshold: float = Query(default=None, ge=-1.0, le=1.0),
    category: list[str] | None = Query(
        default=None,
        description="Repeat to restrict results to one or more category/subcategory slugs.",
    ),
    attributes: str | None = Query(
        default=None,
        description="JSON object of attribute filters, e.g. {\"color\":\"red\"}.",
    ),
    db: Session = Depends(get_db),
    embedding_model: BaseEmbeddingModel = Depends(get_embedding_model_dependency),
    faiss_service: FaissIndexService = Depends(get_faiss_service_dependency),
):
    """
    Given a query image, return the most visually similar products ranked
    by cosine similarity. Category and attribute filters are applied
    after visual retrieval.
    """
    effective_top_k = top_k if top_k is not None else settings.default_top_k
    effective_threshold = (
        similarity_threshold
        if similarity_threshold is not None
        else settings.default_similarity_threshold
    )
    attribute_filters = _parse_attribute_filters(attributes)

    query_image = await _load_query_image(image)
    results, total_matches_found = search_similar_products(
        db,
        query_image=query_image,
        embedding_model=embedding_model,
        faiss_service=faiss_service,
        top_k=effective_top_k,
        similarity_threshold=effective_threshold,
        categories=category,
        attribute_filters=attribute_filters,
    )

    matches = [
        ProductMatch(
            product=ProductResponse.from_product(result.product),
            similarity_score=_clamp_score(result.similarity_score),
            matched_image_id=result.matched_image_id,
        )
        for result in results
    ]

    return RecognitionResponse(
        top_k=effective_top_k,
        similarity_threshold=effective_threshold,
        total_matches_found=total_matches_found,
        applied_category_filters=category or [],
        applied_attribute_filters=attribute_filters,
        matches=matches,
    )


@router.post("/identify", response_model=IdentificationResponse)
async def recognition_identify(
    image: UploadFile = File(...),
    similarity_threshold: float = Query(default=None, ge=-1.0, le=1.0),
    category: list[str] | None = Query(default=None),
    attributes: str | None = Query(default=None),
    db: Session = Depends(get_db),
    embedding_model: BaseEmbeddingModel = Depends(get_embedding_model_dependency),
    faiss_service: FaissIndexService = Depends(get_faiss_service_dependency),
):
    """
    Best-match product identification based on visual similarity.

    This is not a classifier and cannot guarantee exact identity; the
    response clearly reports the method, confidence and threshold.
    """
    effective_threshold = (
        similarity_threshold
        if similarity_threshold is not None
        else settings.default_similarity_threshold
    )
    attribute_filters = _parse_attribute_filters(attributes)
    query_image = await _load_query_image(image)

    best, identified = identify_product(
        db,
        query_image=query_image,
        embedding_model=embedding_model,
        faiss_service=faiss_service,
        similarity_threshold=effective_threshold,
        categories=category,
        attribute_filters=attribute_filters,
    )

    if best is None:
        return IdentificationResponse(
            identified=False,
            confidence=0.0,
            similarity_threshold=effective_threshold,
        )

    score = _clamp_score(best.similarity_score)
    return IdentificationResponse(
        identified=identified,
        confidence=score,
        similarity_threshold=effective_threshold,
        product=ProductResponse.from_product(best.product),
        similarity_score=score,
        matched_image_id=best.matched_image_id,
    )
