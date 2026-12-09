"""
Category metadata service.

Categories are optional metadata, not a hard-coded enum. Products store a
free-form category slug; this service seeds/decorates a registry of known
categories for clients that want display names or attribute hints.

Nothing here is imported by the embedding or FAISS layers.
"""
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.categories.defaults import DEFAULT_CATEGORIES
from app.core.config import settings
from app.core.logging import get_logger
from app.database.models import Category
from app.database.session import db_transaction

logger = get_logger("services.category")


def seed_default_categories(db: Session) -> int:
    """
    Insert any default categories that do not exist yet.

    Idempotent: existing rows are left untouched, so operators can edit
    category metadata without it being overwritten at startup.
    """
    if not settings.seed_default_categories:
        return 0

    existing = {
        row.slug for row in db.execute(select(Category.slug)).all()
    }
    created = 0
    for definition in DEFAULT_CATEGORIES:
        if definition["slug"] in existing:
            continue
        db.add(
            Category(
                slug=definition["slug"],
                name=definition["name"],
                parent_slug=definition.get("parent_slug"),
                description=definition.get("description"),
                attribute_definitions=definition.get("attribute_definitions"),
                is_active=True,
            )
        )
        created += 1

    if created:
        with db_transaction(db):
            pass
        logger.info("default_categories_seeded", count=created)
    return created


def list_categories(db: Session, *, active_only: bool = True) -> list[Category]:
    """Return known categories ordered by display name."""
    stmt = select(Category).order_by(Category.name.asc())
    if active_only:
        stmt = stmt.where(Category.is_active.is_(True))
    return list(db.execute(stmt).scalars().all())


def get_category(db: Session, slug: str) -> Category | None:
    """Return a category by slug, or None."""
    return db.execute(select(Category).where(Category.slug == slug)).scalar_one_or_none()


def upsert_category(db: Session, *, data: dict) -> Category:
    """
    Create or update a category metadata record.

    This configures *metadata* only; it does not affect the recognition
    engine, embedding model, or FAISS index.
    """
    category = get_category(db, data["slug"])
    if category is None:
        category = Category(slug=data["slug"])
        db.add(category)

    category.name = data["name"]
    category.parent_slug = data.get("parent_slug")
    category.description = data.get("description")
    definitions = data.get("attribute_definitions")
    category.attribute_definitions = (
        [d.model_dump() if hasattr(d, "model_dump") else d for d in definitions]
        if definitions is not None
        else None
    )
    category.is_active = data.get("is_active", True)

    with db_transaction(db):
        pass

    logger.info("category_upserted", slug=category.slug)
    return category
