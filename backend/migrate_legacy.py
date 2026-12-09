"""
Legacy saree-catalogue migration utility.

Safely copies the old ``sarees`` + ``faiss_id_mapping`` SQLite demo data
into the generalized Prodexa schema:

    sarees.serial_number  -> products.sku
    sarees.saree_name     -> products.name
    sarees.id             -> products.id (preserved)
    sarees.image_path     -> product_images.image_path
    sarees.embedding      -> product_images.embedding
    old faiss_id mapping  -> faiss_id -> product_images.id

The old database file is left untouched. The FAISS index file is not
modified: because the original FAISS IDs are preserved and image
embeddings are copied byte-for-byte, the existing index stays valid.

Usage (from ``backend/``, with the same DATABASE_URL as the app):

    python migrate_legacy.py                    # saree.db -> configured DB
    python migrate_legacy.py --legacy-db path   # explicit legacy SQLite file

The script is idempotent: if the target already contains products it
does nothing.
"""
import argparse
import sqlite3
import sys
import uuid

from sqlalchemy import func, select

from app.core.config import settings
from app.core.logging import configure_logging, get_logger
from app.database.models import Base, FaissIdMapping, Product, ProductImage
from app.database.session import SessionLocal, engine
from app.services.category_service import seed_default_categories

configure_logging()
logger = get_logger("migrate_legacy")


def _uuid_from_legacy(value) -> uuid.UUID:
    """Legacy SQLite stored UUIDs either with dashes or as 32-char hex."""
    if isinstance(value, uuid.UUID):
        return value
    text = str(value)
    try:
        return uuid.UUID(text)
    except ValueError:
        return uuid.UUID(hex=text)


def _derive_metadata(description: str | None) -> tuple[str | None, dict]:
    """
    Old rows encoded ``<subcategory> | <color> | <pattern>`` in
    ``description``. Convert that into a category-independent
    subcategory + flexible attributes pair.
    """
    if not description:
        return None, {}
    parts = [part.strip() for part in description.split("|")]
    subcategory = parts[0].lower() if parts and parts[0] else None
    attributes: dict = {}
    if len(parts) > 1 and parts[1]:
        attributes["color"] = parts[1]
    if len(parts) > 2 and parts[2]:
        attributes["pattern"] = parts[2]
    return subcategory, attributes


def migrate(legacy_db_path: str) -> int:
    Base.metadata.create_all(bind=engine)

    with SessionLocal() as db:
        seed_default_categories(db)
        existing_products = db.execute(select(func.count()).select_from(Product)).scalar_one()
        if existing_products:
            logger.info("legacy_migration_skipped_target_not_empty", products=existing_products)
            print(f"Target already contains {existing_products} product(s); nothing to migrate.")
            return 0

    try:
        legacy = sqlite3.connect(legacy_db_path)
        legacy.row_factory = sqlite3.Row
    except sqlite3.Error as exc:
        print(f"Cannot open legacy database '{legacy_db_path}': {exc}")
        return 0

    try:
        tables = {
            row[0]
            for row in legacy.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        if "sarees" not in tables:
            print(f"No legacy 'sarees' table found in '{legacy_db_path}'; nothing to migrate.")
            return 0

        legacy_rows = legacy.execute(
            "SELECT id, serial_number, saree_name, description, image_path, "
            "embedding, embedding_dimension, embedding_model FROM sarees"
        ).fetchall()

        mapping_rows = []
        if "faiss_id_mapping" in tables:
            mapping_rows = legacy.execute(
                "SELECT faiss_id, saree_id FROM faiss_id_mapping"
            ).fetchall()
    finally:
        legacy.close()

    if not legacy_rows:
        print("Legacy database contains no products; nothing to migrate.")
        return 0

    legacy_to_image_id: dict[uuid.UUID, uuid.UUID] = {}
    migrated = 0

    with SessionLocal() as db:
        seed_default_categories(db)

        for row in legacy_rows:
            product_id = _uuid_from_legacy(row["id"])
            image_id = uuid.uuid4()
            legacy_to_image_id[product_id] = image_id

            subcategory, attributes = _derive_metadata(row["description"])
            db.add(
                Product(
                    id=product_id,
                    sku=row["serial_number"],
                    name=row["saree_name"],
                    description=row["description"],
                    category="clothing",
                    subcategory=subcategory,
                    brand=None,
                    attributes=attributes,
                )
            )
            db.add(
                ProductImage(
                    id=image_id,
                    product_id=product_id,
                    image_path=row["image_path"],
                    is_primary=True,
                    embedding=row["embedding"],
                    embedding_dimension=row["embedding_dimension"],
                    embedding_model=row["embedding_model"],
                )
            )
            migrated += 1

        # Ensure products/images exist before inserting FK-dependent mappings.
        db.flush()

        # Preserve the original FAISS ID -> product mapping so the existing
        # index remains valid without a rebuild.
        for mapping in mapping_rows:
            legacy_saree_id = _uuid_from_legacy(mapping["saree_id"])
            image_id = legacy_to_image_id.get(legacy_saree_id)
            if image_id is None:
                continue
            db.add(
                FaissIdMapping(faiss_id=int(mapping["faiss_id"]), image_id=image_id)
            )

        db.commit()

    print(
        f"Migrated {migrated} product(s) from '{legacy_db_path}'. "
        "The legacy database was left untouched."
    )
    logger.info("legacy_migration_completed", products=migrated, legacy_db=legacy_db_path)
    return migrated


def main() -> int:
    parser = argparse.ArgumentParser(description="Migrate legacy saree data into Prodexa.")
    parser.add_argument(
        "--legacy-db",
        default="saree.db",
        help="Path to the legacy SQLite database (default: saree.db)",
    )
    args = parser.parse_args()
    migrate(args.legacy_db)
    return 0


if __name__ == "__main__":
    sys.exit(main())
