"""Test the safe migration path from the legacy saree schema."""
import sqlite3
import tempfile
import uuid
from pathlib import Path

import numpy as np

from app.database.models import FaissIdMapping, Product, ProductImage
from app.database.session import SessionLocal
from migrate_legacy import migrate


def _make_embedding() -> bytes:
    vector = np.linspace(0.01, 0.02, 768, dtype=np.float32)
    vector /= np.linalg.norm(vector)
    return vector.tobytes()


def test_legacy_saree_database_is_migrated_without_data_loss():
    legacy_dir = Path(tempfile.mkdtemp(prefix="prodexa-legacy-"))
    legacy_path = legacy_dir / "saree.db"
    product_id = uuid.uuid4()
    embedding = _make_embedding()

    connection = sqlite3.connect(legacy_path)
    connection.executescript(
        """
        CREATE TABLE sarees (
            id TEXT PRIMARY KEY,
            serial_number VARCHAR(64) NOT NULL,
            saree_name VARCHAR(255) NOT NULL,
            description TEXT,
            image_path VARCHAR(512) NOT NULL,
            embedding BLOB NOT NULL,
            embedding_dimension INTEGER NOT NULL,
            embedding_model VARCHAR(128) NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL
        );
        CREATE TABLE faiss_id_mapping (
            faiss_id INTEGER PRIMARY KEY,
            saree_id TEXT NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL
        );
        """
    )
    legacy_id = product_id.hex
    connection.execute(
        "INSERT INTO sarees (id, serial_number, saree_name, description, image_path, "
        "embedding, embedding_dimension, embedding_model) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            legacy_id,
            "SR-001",
            "Maroon Zari Saree",
            "Sarees | Maroon | Zari",
            "legacy-image.jpg",
            embedding,
            768,
            "mock-embedding-model",
        ),
    )
    connection.execute(
        "INSERT INTO faiss_id_mapping (faiss_id, saree_id) VALUES (?, ?)",
        (7, legacy_id),
    )
    connection.commit()
    connection.close()

    migrated = migrate(str(legacy_path))
    assert migrated == 1
    assert legacy_path.exists(), "the legacy database must be preserved"

    with SessionLocal() as db:
        products = db.query(Product).all()
        assert len(products) == 1
        product = products[0]
        assert product.id == product_id
        assert product.sku == "SR-001"
        assert product.name == "Maroon Zari Saree"
        assert product.category == "clothing"
        assert product.subcategory == "sarees"
        assert product.attributes == {"color": "Maroon", "pattern": "Zari"}

        images = db.query(ProductImage).all()
        assert len(images) == 1
        image = images[0]
        assert image.image_path == "legacy-image.jpg"
        assert image.embedding == embedding
        assert image.embedding_dimension == 768

        mapping = db.query(FaissIdMapping).all()
        assert len(mapping) == 1
        assert mapping[0].faiss_id == 7
        assert mapping[0].image_id == image.id

    # The migration is idempotent.
    assert migrate(str(legacy_path)) == 0
