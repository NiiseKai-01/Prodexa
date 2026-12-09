"""
FAISS rebuild service.

Regenerates the FAISS index and ``faiss_id_mapping`` table entirely from
the ``product_images`` table (the embedding source of truth). Used as a
recovery mechanism if the index is lost, corrupted, or has drifted out
of sync with the relational database.
"""
import time

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.logging import get_logger
from app.database.models import Product, ProductImage
from app.services import faiss_mapping_service
from app.services.faiss_service import FaissIndexService

logger = get_logger("services.faiss_rebuild")


def rebuild_faiss_index(db: Session, *, faiss_service: FaissIndexService) -> dict:
    """
    Full rebuild: wipe the FAISS index and mapping table, then re-add
    every product image embedding currently stored in the database.

    Mapping rows are committed as one transaction. The in-memory index is
    only written to disk after a successful rebuild, so a failure leaves
    the previous on-disk index untouched.
    """
    start = time.monotonic()

    stmt = select(ProductImage.id, ProductImage.embedding, ProductImage.embedding_dimension)
    rows = db.execute(stmt).all()

    if not rows:
        faiss_service.reset()
        faiss_mapping_service.clear_all_mappings(db)
        db.commit()
        faiss_mapping_service.reset_id_counter_cache()
        faiss_service.save()
        duration = time.monotonic() - start
        logger.info("faiss_rebuild_completed_empty", duration_seconds=duration)
        return {
            "status": "success",
            "total_vectors_indexed": 0,
            "duration_seconds": duration,
        }

    dimension = faiss_service.dimension
    mismatched = [r for r in rows if r.embedding_dimension != dimension]
    if mismatched:
        logger.warning(
            "faiss_rebuild_dimension_mismatch_skipping_rows",
            count=len(mismatched),
            expected_dimension=dimension,
        )
    valid_rows = [r for r in rows if r.embedding_dimension == dimension]

    faiss_mapping_service.clear_all_mappings(db)
    faiss_mapping_service.reset_id_counter_cache()

    faiss_ids = []
    embeddings = []
    for row in valid_rows:
        faiss_id = faiss_mapping_service.allocate_faiss_id(db, row.id)
        faiss_ids.append(faiss_id)
        embeddings.append(np.frombuffer(row.embedding, dtype=np.float32))

    db.commit()

    faiss_service.reset()
    if faiss_ids:
        faiss_service.add_batch(np.array(faiss_ids, dtype=np.int64), np.stack(embeddings))
    faiss_service.save()

    duration = time.monotonic() - start
    logger.info(
        "faiss_rebuild_completed",
        total_vectors_indexed=len(faiss_ids),
        skipped_dimension_mismatch=len(mismatched),
        duration_seconds=duration,
    )

    return {
        "status": "success",
        "total_vectors_indexed": len(faiss_ids),
        "skipped_dimension_mismatch": len(mismatched),
        "duration_seconds": duration,
    }


def get_faiss_status(db: Session, *, faiss_service: FaissIndexService) -> dict:
    """Report whether FAISS and the relational database are in sync."""
    total_in_index = faiss_service.total_vectors
    total_products = db.execute(select(func.count()).select_from(Product)).scalar_one()
    total_images = db.execute(select(func.count()).select_from(ProductImage)).scalar_one()

    return {
        "index_exists": faiss_service.is_loaded(),
        "total_vectors": total_in_index,
        "total_products_in_db": total_products,
        "total_images_in_db": total_images,
        "in_sync": total_in_index == total_images,
        "index_type": "IndexIDMap(IndexFlatIP)",
        "embedding_dimension": faiss_service.dimension,
    }
