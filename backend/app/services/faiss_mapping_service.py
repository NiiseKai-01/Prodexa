"""
FAISS ID mapping service.

Manages the durable ``faiss_id <-> product_image_id`` relationship stored
in the ``faiss_id_mapping`` relational table. This module never touches
the FAISS index file itself; ``faiss_service.py`` never touches the
database. ``recognition_service.py`` coordinates the two.

FAISS index positions shift and are reused after removals, so they can
never be trusted as durable identifiers. This table is the durable map.
"""
import itertools
import threading
import uuid

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.logging import get_logger
from app.database.models import FaissIdMapping

logger = get_logger("services.faiss_mapping")

# In-memory monotonic counter for allocating new FAISS IDs within this
# process. Seeded from the DB's current max on first use so restarts never
# reuse an ID that's still referenced by an existing FAISS vector.
_id_counter: itertools.count | None = None
_counter_lock = threading.Lock()


def _get_id_counter(db: Session) -> itertools.count:
    global _id_counter
    if _id_counter is None:
        with _counter_lock:
            if _id_counter is None:
                current_max = db.execute(select(func.max(FaissIdMapping.faiss_id))).scalar()
                start = (current_max or 0) + 1
                _id_counter = itertools.count(start=start)
                logger.info("faiss_id_counter_initialized", start=start)
    return _id_counter


def allocate_faiss_id(db: Session, image_id: uuid.UUID) -> int:
    """
    Allocate a new, never-before-used FAISS ID for a product image and
    persist the mapping row. The caller commits the transaction
    (typically alongside the ProductImage insert, atomically).
    """
    counter = _get_id_counter(db)
    new_id = next(counter)
    mapping = FaissIdMapping(faiss_id=new_id, image_id=image_id)
    db.add(mapping)
    return new_id


def get_faiss_id_for_image(db: Session, image_id: uuid.UUID) -> int | None:
    """Look up the FAISS ID for a given product image UUID, if one exists."""
    stmt = select(FaissIdMapping.faiss_id).where(FaissIdMapping.image_id == image_id)
    return db.execute(stmt).scalar_one_or_none()


def get_image_id_for_faiss_id(db: Session, faiss_id: int):
    """Look up the product image UUID for a given FAISS ID, if one exists."""
    stmt = select(FaissIdMapping.image_id).where(FaissIdMapping.faiss_id == faiss_id)
    return db.execute(stmt).scalar_one_or_none()


def get_image_ids_for_faiss_ids(db: Session, faiss_ids: list[int]) -> dict[int, uuid.UUID]:
    """Batch lookup: FAISS ID -> product image UUID (used after a search)."""
    if not faiss_ids:
        return {}
    stmt = select(FaissIdMapping.faiss_id, FaissIdMapping.image_id).where(
        FaissIdMapping.faiss_id.in_(faiss_ids)
    )
    rows = db.execute(stmt).all()
    return {row.faiss_id: row.image_id for row in rows}


def delete_mapping_for_image(db: Session, image_id: uuid.UUID) -> int | None:
    """
    Delete the mapping row for an image (used when an image is deleted).
    Returns the freed faiss_id so the caller can remove it from FAISS too.
    """
    faiss_id = get_faiss_id_for_image(db, image_id)
    if faiss_id is None:
        return None
    stmt = select(FaissIdMapping).where(FaissIdMapping.image_id == image_id)
    mapping = db.execute(stmt).scalar_one_or_none()
    if mapping is not None:
        db.delete(mapping)
    return faiss_id


def get_all_mappings(db: Session) -> list[tuple[int, uuid.UUID]]:
    """Return all ``(faiss_id, image_id)`` pairs — used by rebuild/status."""
    stmt = select(FaissIdMapping.faiss_id, FaissIdMapping.image_id)
    rows = db.execute(stmt).all()
    return [(row.faiss_id, row.image_id) for row in rows]


def clear_all_mappings(db: Session) -> None:
    """Delete every mapping row — used at the start of a full rebuild."""
    db.query(FaissIdMapping).delete()


def reset_id_counter_cache() -> None:
    """Clear the in-process ID counter so it re-seeds from the DB on next use."""
    global _id_counter
    with _counter_lock:
        _id_counter = None
