"""
Recognition service.

Core "search by image" flow:

    query image -> embedding -> FAISS nearest neighbours ->
    FAISS ID -> product image ID mapping -> database lookup ->
    optional category/attribute filtering -> ranked unique products

Visual similarity and metadata filtering are deliberately separate:
two products from different categories may be visually similar, but a
caller may restrict results to selected categories/attributes.
"""
from typing import Any

from PIL import Image
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.ai.base_model import BaseEmbeddingModel
from app.core.config import settings
from app.core.logging import get_logger
from app.database.models import Product, ProductImage
from app.services import faiss_mapping_service
from app.services.faiss_service import FaissIndexService

logger = get_logger("services.recognition")


class ProductSearchResult:
    """A single search result: a Product plus its similarity score."""

    __slots__ = ("product", "similarity_score", "matched_image_id")

    def __init__(self, product: Product, similarity_score: float, matched_image_id):
        self.product = product
        self.similarity_score = similarity_score
        self.matched_image_id = matched_image_id


def _normalize_filter_value(value: Any) -> Any:
    if isinstance(value, str):
        return value.strip().lower()
    return value


def _attribute_matches(attributes: dict[str, Any] | None, filters: dict[str, Any] | None) -> bool:
    """Return True when every requested attribute matches (subset match)."""
    if not filters:
        return True
    attributes = attributes or {}
    for key, expected in filters.items():
        if key not in attributes:
            return False
        actual = attributes[key]
        if isinstance(actual, str) and isinstance(expected, str):
            if actual.strip().lower() != expected.strip().lower():
                return False
        elif actual != expected:
            return False
    return True


def _matches_filters(
    product: Product,
    categories: set[str] | None,
    attribute_filters: dict[str, Any] | None,
) -> bool:
    if categories:
        # Category filters also match subcategory slugs, which is useful
        # for hierarchical UIs (e.g. category=footwear, subcategory=running).
        if product.category.lower() not in categories and (
            not product.subcategory or product.subcategory.lower() not in categories
        ):
            return False
    return _attribute_matches(product.attributes, attribute_filters)


def search_similar_products(
    db: Session,
    *,
    query_image: Image.Image,
    embedding_model: BaseEmbeddingModel,
    faiss_service: FaissIndexService,
    top_k: int,
    similarity_threshold: float,
    categories: list[str] | None = None,
    attribute_filters: dict[str, Any] | None = None,
) -> tuple[list[ProductSearchResult], int]:
    """
    Return up to ``top_k`` unique products visually similar to the query.

    ``total_matches_found`` counts unique products that passed the
    threshold and filters before truncation, so callers can tell there
    were more matches than fit in ``top_k``.
    """
    query_embedding = embedding_model.generate_embedding(query_image)

    total_vectors = faiss_service.total_vectors
    if total_vectors == 0:
        logger.info("recognition_no_index_results")
        return [], 0

    has_filters = bool(categories or attribute_filters)
    if has_filters:
        # Filters can exclude many candidates, and multiple images can map
        # to the same product, so consider the whole index.
        candidate_k = total_vectors
    else:
        candidate_k = min(
            total_vectors,
            max(top_k, top_k * max(1, settings.recognition_candidate_multiplier)),
        )

    scores, faiss_ids = faiss_service.search(query_embedding, top_k=candidate_k)
    if len(faiss_ids) == 0:
        logger.info("recognition_no_index_results")
        return [], 0

    passing = [
        (int(fid), float(score))
        for fid, score in zip(faiss_ids, scores)
        if fid != -1 and score >= similarity_threshold
    ]
    if not passing:
        logger.info("recognition_no_matches_above_threshold", threshold=similarity_threshold)
        return [], 0

    passing_ids = [fid for fid, _ in passing]
    faiss_id_to_image_id = faiss_mapping_service.get_image_ids_for_faiss_ids(db, passing_ids)

    image_ids = [image_id for image_id in faiss_id_to_image_id.values() if image_id is not None]
    images_by_id: dict[Any, ProductImage] = {}
    if image_ids:
        stmt = (
            select(ProductImage)
            .options(selectinload(ProductImage.product).selectinload(Product.images))
            .where(ProductImage.id.in_(image_ids))
        )
        images_by_id = {img.id: img for img in db.execute(stmt).scalars().all()}

    normalized_categories = (
        {c.strip().lower() for c in categories if c and c.strip()} if categories else None
    )

    results: list[ProductSearchResult] = []
    seen_products: set = set()

    for faiss_id, score in passing:
        image_id = faiss_id_to_image_id.get(faiss_id)
        if image_id is None:
            logger.warning("faiss_id_missing_from_mapping", faiss_id=faiss_id)
            continue

        image = images_by_id.get(image_id)
        if image is None:
            logger.warning("mapped_image_not_found_in_db", faiss_id=faiss_id, image_id=str(image_id))
            continue

        product = image.product
        if product is None:  # pragma: no cover - FK guarantees this
            logger.warning("mapped_product_not_found_in_db", image_id=str(image_id))
            continue

        if not _matches_filters(product, normalized_categories, attribute_filters):
            continue

        # Multiple images of one product may all be close to the query;
        # return each product once, with its best-scoring image.
        if product.id in seen_products:
            continue
        seen_products.add(product.id)

        results.append(
            ProductSearchResult(
                product=product,
                similarity_score=score,
                matched_image_id=image.id,
            )
        )

    total_matches_found = len(results)
    results = results[:top_k]

    logger.info(
        "recognition_completed",
        total_matches_found=total_matches_found,
        returned=len(results),
        top_k=top_k,
        category_filters=list(normalized_categories or []),
        has_attribute_filters=bool(attribute_filters),
    )
    return results, total_matches_found


def identify_product(
    db: Session,
    *,
    query_image: Image.Image,
    embedding_model: BaseEmbeddingModel,
    faiss_service: FaissIndexService,
    similarity_threshold: float,
    categories: list[str] | None = None,
    attribute_filters: dict[str, Any] | None = None,
) -> tuple[ProductSearchResult | None, bool]:
    """
    Best-match identification based on visual similarity.

    Returns ``(best_match, identified)``. This intentionally does not
    claim exact SKU-level recognition: ``identified`` is only true when
    the best visual match meets the caller's threshold.
    """
    results, _ = search_similar_products(
        db,
        query_image=query_image,
        embedding_model=embedding_model,
        faiss_service=faiss_service,
        top_k=1,
        similarity_threshold=-1.0,
        categories=categories,
        attribute_filters=attribute_filters,
    )
    if not results:
        return None, False
    best = results[0]
    return best, best.similarity_score >= similarity_threshold
