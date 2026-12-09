"""
Product catalogue service.

Orchestrates the storage backend, embedding model, relational database,
and FAISS index/mapping for creating, reading, updating and deleting
products and their images.

Ordering discipline (important for correctness):
  CREATE: generate embeddings -> save image files -> DB inserts + FAISS
          mapping rows (one transaction) -> add vectors to FAISS -> save
          index. If any step before commit fails, saved files are
          cleaned up. FAISS is updated last because it is derivable from
          the database via /faiss/rebuild.
  DELETE: remove vectors from FAISS -> delete DB rows + mappings (one
          transaction) -> delete image files. Files go last so a failure
          leaves an orphaned (recoverable) file, never a dangling DB
          reference.
"""
import uuid
from typing import Any

import numpy as np
from PIL import Image
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, selectinload

from app.ai.base_model import BaseEmbeddingModel
from app.core.exceptions import (
    DuplicateSKUError,
    ProductImageNotFoundError,
    ProductNotFoundError,
)
from app.core.logging import get_logger
from app.database.models import Product, ProductImage
from app.database.session import db_transaction
from app.services import faiss_mapping_service
from app.services.faiss_service import FaissIndexService
from app.storage.base_storage import BaseStorageBackend

logger = get_logger("services.product")


def _serialize_embedding(embedding: np.ndarray) -> bytes:
    return np.ascontiguousarray(embedding, dtype=np.float32).tobytes()


def _deserialize_embedding(raw: bytes, dimension: int) -> np.ndarray:
    return np.frombuffer(raw, dtype=np.float32).reshape(dimension)


def _load_product(db: Session, product_id: uuid.UUID) -> Product:
    stmt = select(Product).options(selectinload(Product.images)).where(Product.id == product_id)
    product = db.execute(stmt).scalar_one_or_none()
    if product is None:
        raise ProductNotFoundError(str(product_id))
    return product


def create_product(
    db: Session,
    *,
    sku: str,
    name: str,
    description: str | None,
    category: str,
    subcategory: str | None,
    brand: str | None,
    attributes: dict[str, Any] | None,
    images: list[dict],
    embedding_model: BaseEmbeddingModel,
    storage: BaseStorageBackend,
    faiss_service: FaissIndexService,
    defer_faiss_write: bool = False,
) -> tuple[Product, list[int], list[np.ndarray]]:
    """
    Create a product with one or more images.

    ``images`` is a list of dicts with keys ``image_bytes``,
    ``original_filename`` and ``pil_image``. The first image becomes the
    primary image.

    Returns ``(product, faiss_ids, embeddings)``. When
    ``defer_faiss_write`` is true the caller is responsible for a single
    batched FAISS write at the end of a bulk operation.
    """
    existing = db.execute(select(Product.id).where(Product.sku == sku)).scalar_one_or_none()
    if existing is not None:
        raise DuplicateSKUError(sku)

    if not images:
        from app.core.exceptions import MissingImageError

        raise MissingImageError()

    pil_images = [item["pil_image"] for item in images]
    if hasattr(embedding_model, "generate_embeddings_batch"):
        embeddings = list(embedding_model.generate_embeddings_batch(pil_images))
    else:  # pragma: no cover - fallback for custom models implementing only the single path
        embeddings = [embedding_model.generate_embedding(img) for img in pil_images]

    saved_paths: list[str] = []
    try:
        product = Product(
            id=uuid.uuid4(),
            sku=sku,
            name=name,
            description=description,
            category=category or "uncategorized",
            subcategory=subcategory,
            brand=brand,
            attributes=dict(attributes or {}),
        )
        db.add(product)
        db.flush()

        image_rows: list[ProductImage] = []
        for index, (item, embedding) in enumerate(zip(images, embeddings)):
            image_path = storage.save(item["image_bytes"], item["original_filename"])
            saved_paths.append(image_path)
            image_row = ProductImage(
                id=uuid.uuid4(),
                product_id=product.id,
                image_path=image_path,
                is_primary=(index == 0),
                embedding=_serialize_embedding(embedding),
                embedding_dimension=embedding_model.embedding_dimension,
                embedding_model=embedding_model.model_name,
            )
            db.add(image_row)
            image_rows.append(image_row)

        db.flush()  # populate image IDs before allocating FAISS IDs

        faiss_ids = [
            faiss_mapping_service.allocate_faiss_id(db, image_row.id)
            for image_row in image_rows
        ]

        with db_transaction(db):
            pass  # commits product + images + mapping rows atomically

    except Exception:
        for path in saved_paths:
            try:
                storage.delete(path)
            except Exception:  # pragma: no cover - best-effort cleanup
                logger.warning("cleanup_delete_failed", path=path)
        raise

    if not defer_faiss_write:
        try:
            faiss_service.add_batch(
                np.array(faiss_ids, dtype=np.int64), np.stack(embeddings)
            )
            faiss_service.save()
        except Exception as exc:
            # DB is already committed (source of truth). Index drift is
            # recoverable via POST /faiss/rebuild.
            logger.error(
                "faiss_index_update_failed_after_db_commit",
                product_id=str(product.id),
                faiss_ids=faiss_ids,
                error=str(exc),
            )

    logger.info(
        "product_created",
        product_id=str(product.id),
        sku=sku,
        category=category,
        image_count=len(images),
        deferred=defer_faiss_write,
    )
    return product, faiss_ids, embeddings


def create_products_bulk(
    db: Session,
    *,
    items: list[dict],
    embedding_model: BaseEmbeddingModel,
    storage: BaseStorageBackend,
    faiss_service: FaissIndexService,
) -> list[dict]:
    """
    Create multiple products, touching FAISS once at the end of the batch.

    Each item is processed independently — one failure does not abort the
    rest. Returns per-item result dicts in the same order as ``items``.
    """
    results: list[dict] = []
    faiss_ids: list[int] = []
    embeddings: list[np.ndarray] = []

    for item in items:
        filename = item.get("original_filename", item.get("sku", "unknown"))
        try:
            product, allocated_ids, vectors = create_product(
                db,
                sku=item["sku"],
                name=item["name"],
                description=item.get("description"),
                category=item.get("category") or "uncategorized",
                subcategory=item.get("subcategory"),
                brand=item.get("brand"),
                attributes=item.get("attributes"),
                images=[
                    {
                        "image_bytes": item["image_bytes"],
                        "original_filename": item["original_filename"],
                        "pil_image": item["pil_image"],
                    }
                ],
                embedding_model=embedding_model,
                storage=storage,
                faiss_service=faiss_service,
                defer_faiss_write=True,
            )
            results.append({"success": True, "product": product})
            faiss_ids.extend(allocated_ids)
            embeddings.extend(vectors)
        except Exception as exc:
            logger.error("bulk_create_item_failed", filename=filename, error=str(exc))
            results.append({"success": False, "filename": filename, "error": str(exc)})

    if faiss_ids:
        try:
            faiss_service.add_batch(np.array(faiss_ids, dtype=np.int64), np.stack(embeddings))
            faiss_service.save()
        except Exception as exc:
            logger.error(
                "faiss_bulk_index_update_failed_after_db_commit",
                count=len(faiss_ids),
                error=str(exc),
            )

    logger.info(
        "bulk_create_completed",
        total=len(items),
        succeeded=sum(1 for r in results if r["success"]),
        failed=sum(1 for r in results if not r["success"]),
    )
    return results


def get_product_by_id(db: Session, product_id: uuid.UUID) -> Product:
    """Fetch a single product by ID. Raises ProductNotFoundError if missing."""
    return _load_product(db, product_id)


def list_products(
    db: Session,
    *,
    page: int = 1,
    page_size: int = 20,
    category: str | None = None,
    subcategory: str | None = None,
    query: str | None = None,
) -> tuple[list[Product], int]:
    """Return a page of products (newest first) plus the total matching count."""
    filters = []
    if category:
        filters.append(Product.category == category)
    if subcategory:
        filters.append(Product.subcategory == subcategory)
    if query:
        pattern = f"%{query}%"
        filters.append(or_(Product.name.ilike(pattern), Product.sku.ilike(pattern)))

    count_stmt = select(func.count()).select_from(Product)
    if filters:
        count_stmt = count_stmt.where(*filters)
    total = db.execute(count_stmt).scalar_one()

    stmt = (
        select(Product)
        .options(selectinload(Product.images))
        .order_by(Product.created_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    )
    if filters:
        stmt = stmt.where(*filters)
    items = list(db.execute(stmt).scalars().all())
    return items, total


def update_product(
    db: Session, product_id: uuid.UUID, *, updates: dict[str, Any]
) -> Product:
    """
    Update universal product metadata only.

    Image/embedding replacement goes through the image endpoints so the
    embedding, FAISS entry and stored file stay consistent.
    """
    product = _load_product(db, product_id)

    for field in ("name", "description", "category", "subcategory", "brand"):
        if field in updates:
            value = updates[field]
            if field == "category" and not value:
                value = "uncategorized"
            setattr(product, field, value)

    if "attributes" in updates:
        product.attributes = dict(updates["attributes"] or {})

    with db_transaction(db):
        pass

    logger.info("product_updated", product_id=str(product_id))
    return product


def delete_product(
    db: Session,
    product_id: uuid.UUID,
    *,
    storage: BaseStorageBackend,
    faiss_service: FaissIndexService,
) -> None:
    """Delete a product and all of its images, vectors, mappings and files."""
    product = _load_product(db, product_id)
    image_paths = [img.image_path for img in product.images]

    faiss_ids = [
        faiss_id
        for img in product.images
        if (faiss_id := faiss_mapping_service.get_faiss_id_for_image(db, img.id)) is not None
    ]
    if faiss_ids:
        try:
            faiss_service.remove_batch(np.array(faiss_ids, dtype=np.int64))
            faiss_service.save()
        except Exception as exc:
            logger.error(
                "faiss_removal_failed_continuing_with_db_delete",
                product_id=str(product_id),
                faiss_ids=faiss_ids,
                error=str(exc),
            )

    for image in product.images:
        faiss_mapping_service.delete_mapping_for_image(db, image.id)

    db.delete(product)
    with db_transaction(db):
        pass

    for path in image_paths:
        try:
            storage.delete(path)
        except Exception as exc:  # pragma: no cover - best-effort cleanup
            logger.warning("stored_image_delete_failed", path=path, error=str(exc))

    logger.info("product_deleted", product_id=str(product_id), images=len(image_paths))


def add_product_image(
    db: Session,
    product_id: uuid.UUID,
    *,
    image_bytes: bytes,
    original_filename: str,
    pil_image: Image.Image,
    embedding_model: BaseEmbeddingModel,
    storage: BaseStorageBackend,
    faiss_service: FaissIndexService,
    is_primary: bool = False,
) -> ProductImage:
    """Add a new image (and therefore a new embedding/vector) to a product."""
    product = _load_product(db, product_id)
    embedding = embedding_model.generate_embedding(pil_image)
    image_path = storage.save(image_bytes, original_filename)

    try:
        if is_primary:
            for existing in product.images:
                existing.is_primary = False

        image = ProductImage(
            id=uuid.uuid4(),
            product_id=product.id,
            image_path=image_path,
            is_primary=is_primary or not product.images,
            embedding=_serialize_embedding(embedding),
            embedding_dimension=embedding_model.embedding_dimension,
            embedding_model=embedding_model.model_name,
        )
        db.add(image)
        db.flush()
        faiss_id = faiss_mapping_service.allocate_faiss_id(db, image.id)
        with db_transaction(db):
            pass
    except Exception:
        storage.delete(image_path)
        raise

    try:
        faiss_service.add(faiss_id, embedding)
        faiss_service.save()
    except Exception as exc:
        logger.error(
            "faiss_index_update_failed_after_db_commit",
            product_id=str(product_id),
            image_id=str(image.id),
            faiss_id=faiss_id,
            error=str(exc),
        )

    logger.info("product_image_added", product_id=str(product_id), image_id=str(image.id))
    return image


def delete_product_image(
    db: Session,
    product_id: uuid.UUID,
    image_id: uuid.UUID,
    *,
    storage: BaseStorageBackend,
    faiss_service: FaissIndexService,
) -> None:
    """Delete one image, its embedding, FAISS vector, mapping and stored file."""
    product = _load_product(db, product_id)
    image = next((img for img in product.images if img.id == image_id), None)
    if image is None:
        raise ProductImageNotFoundError(str(image_id))

    faiss_id = faiss_mapping_service.get_faiss_id_for_image(db, image.id)
    if faiss_id is not None:
        try:
            faiss_service.remove(faiss_id)
            faiss_service.save()
        except Exception as exc:
            logger.error(
                "faiss_removal_failed_continuing_with_db_delete",
                image_id=str(image_id),
                error=str(exc),
            )

    faiss_mapping_service.delete_mapping_for_image(db, image.id)
    was_primary = image.is_primary
    image_path = image.image_path
    db.delete(image)
    db.flush()

    if was_primary:
        remaining = [img for img in product.images if img.id != image_id]
        if remaining:
            remaining[0].is_primary = True

    with db_transaction(db):
        pass

    storage.delete(image_path)
    logger.info("product_image_deleted", product_id=str(product_id), image_id=str(image_id))


def get_product_image(db: Session, image_id: uuid.UUID) -> ProductImage | None:
    """Fetch a product image by ID (used by recognition bookkeeping)."""
    return db.get(ProductImage, image_id)
