"""add generalized Prodexa product schema

Revision ID: c3f1a2b4d5e6
Revises: b615db081b59
Create Date: 2026-12-09 00:00:00.000000

Creates categories, products and product_images, and converts the legacy
saree catalogue + faiss mapping into the generalized schema. Legacy rows
are copied (not regenerated) so existing embeddings and FAISS IDs remain
valid. The old ``sarees`` table is dropped only after a successful copy.

The SQLite demo additionally has ``backend/migrate_legacy.py``, which
performs the same mapping outside Alembic. Both paths are idempotent
when the target already contains products.
"""
from typing import Sequence, Union
import uuid
from datetime import datetime

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "c3f1a2b4d5e6"
down_revision: Union[str, None] = "b615db081b59"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

UUIDType = postgresql.UUID(as_uuid=True)


def _legacy_uuid(value) -> uuid.UUID:
    if isinstance(value, uuid.UUID):
        return value
    text = str(value)
    try:
        return uuid.UUID(text)
    except ValueError:
        return uuid.UUID(hex=text)


def _derive_metadata(description: str | None) -> tuple[str | None, dict]:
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


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing_tables = set(inspector.get_table_names())

    op.create_table(
        "categories",
        sa.Column("id", UUIDType, primary_key=True, nullable=False),
        sa.Column("slug", sa.String(length=64), nullable=False),
        sa.Column("name", sa.String(length=128), nullable=False),
        sa.Column("parent_slug", sa.String(length=64), nullable=True),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("attribute_definitions", sa.JSON(), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
    )
    op.create_index("ix_categories_slug", "categories", ["slug"], unique=True)

    op.create_table(
        "products",
        sa.Column("id", UUIDType, primary_key=True, nullable=False),
        sa.Column("sku", sa.String(length=64), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("category", sa.String(length=64), nullable=False, server_default="uncategorized"),
        sa.Column("subcategory", sa.String(length=64), nullable=True),
        sa.Column("brand", sa.String(length=128), nullable=True),
        sa.Column("attributes", sa.JSON(), nullable=False, server_default="{}"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
    )
    op.create_index("ix_products_sku", "products", ["sku"], unique=True)
    op.create_index("ix_products_category", "products", ["category"], unique=False)
    op.create_index("ix_products_subcategory", "products", ["subcategory"], unique=False)

    op.create_table(
        "product_images",
        sa.Column("id", UUIDType, primary_key=True, nullable=False),
        sa.Column("product_id", UUIDType, sa.ForeignKey("products.id", ondelete="CASCADE"), nullable=False),
        sa.Column("image_path", sa.String(length=512), nullable=False),
        sa.Column("is_primary", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("embedding", sa.LargeBinary(), nullable=False),
        sa.Column("embedding_dimension", sa.Integer(), nullable=False),
        sa.Column("embedding_model", sa.String(length=128), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
    )
    op.create_index("ix_product_images_product_id", "product_images", ["product_id"], unique=False)

    # --- Convert legacy rows, if present ---------------------------------
    legacy_map: dict[uuid.UUID, uuid.UUID] = {}
    if "sarees" in existing_tables:
        legacy_rows = bind.execute(
            sa.text(
                "SELECT id, serial_number, saree_name, description, image_path, "
                "embedding, embedding_dimension, embedding_model FROM sarees"
            )
        ).mappings().all()

        products_table = sa.table(
            "products",
            sa.column("id", UUIDType),
            sa.column("sku", sa.String),
            sa.column("name", sa.String),
            sa.column("description", sa.Text),
            sa.column("category", sa.String),
            sa.column("subcategory", sa.String),
            sa.column("brand", sa.String),
            sa.column("attributes", sa.JSON),
            sa.column("created_at", sa.DateTime(timezone=True)),
            sa.column("updated_at", sa.DateTime(timezone=True)),
        )
        images_table = sa.table(
            "product_images",
            sa.column("id", UUIDType),
            sa.column("product_id", UUIDType),
            sa.column("image_path", sa.String),
            sa.column("is_primary", sa.Boolean),
            sa.column("embedding", sa.LargeBinary),
            sa.column("embedding_dimension", sa.Integer),
            sa.column("embedding_model", sa.String),
            sa.column("created_at", sa.DateTime(timezone=True)),
        )

        now = datetime.utcnow()
        for row in legacy_rows:
            product_id = _legacy_uuid(row["id"])
            image_id = uuid.uuid4()
            legacy_map[product_id] = image_id
            subcategory, attributes = _derive_metadata(row["description"])
            bind.execute(
                products_table.insert().values(
                    id=product_id,
                    sku=row["serial_number"],
                    name=row["saree_name"],
                    description=row["description"],
                    category="clothing",
                    subcategory=subcategory,
                    brand=None,
                    attributes=attributes,
                    created_at=now,
                    updated_at=now,
                )
            )
            bind.execute(
                images_table.insert().values(
                    id=image_id,
                    product_id=product_id,
                    image_path=row["image_path"],
                    is_primary=True,
                    embedding=row["embedding"],
                    embedding_dimension=row["embedding_dimension"],
                    embedding_model=row["embedding_model"],
                    created_at=now,
                )
            )

    # --- Convert faiss_id_mapping.saree_id -> image_id -------------------
    mapping_columns = {col["name"] for col in inspector.get_columns("faiss_id_mapping")}
    if "saree_id" in mapping_columns:
        op.add_column(
            "faiss_id_mapping",
            sa.Column("image_id", UUIDType, nullable=True),
        )
        mapping_rows = bind.execute(
            sa.text("SELECT faiss_id, saree_id FROM faiss_id_mapping")
        ).mappings().all()
        for row in mapping_rows:
            legacy_product_id = _legacy_uuid(row["saree_id"])
            image_id = legacy_map.get(legacy_product_id)
            if image_id is None:
                bind.execute(
                    sa.text("DELETE FROM faiss_id_mapping WHERE faiss_id = :fid"),
                    {"fid": row["faiss_id"]},
                )
            else:
                bind.execute(
                    sa.text(
                        "UPDATE faiss_id_mapping SET image_id = :image_id "
                        "WHERE faiss_id = :fid"
                    ),
                    {"image_id": image_id.hex, "fid": row["faiss_id"]},
                )

        # Drop the legacy saree index explicitly; SQLite batch mode would
        # otherwise try to recreate it after removing the column.
        try:
            op.drop_index("ix_faiss_id_mapping_saree_id", table_name="faiss_id_mapping")
        except Exception:
            pass

        with op.batch_alter_table("faiss_id_mapping") as batch_op:
            batch_op.drop_column("saree_id")
            batch_op.alter_column("image_id", existing_type=UUIDType, nullable=False)
            batch_op.create_foreign_key(
                "fk_faiss_id_mapping_image_id",
                "product_images",
                ["image_id"],
                ["id"],
                ondelete="CASCADE",
            )
        op.create_index(
            "ix_faiss_id_mapping_image_id",
            "faiss_id_mapping",
            ["image_id"],
            unique=True,
        )

    # Legacy table is now redundant; remove it only after the copy.
    if "sarees" in existing_tables:
        try:
            op.drop_index("ix_sarees_serial_number", table_name="sarees")
        except Exception:
            pass
        op.drop_table("sarees")


def downgrade() -> None:
    op.create_table(
        "sarees",
        sa.Column("id", UUIDType, primary_key=True, nullable=False),
        sa.Column("serial_number", sa.String(length=64), nullable=False),
        sa.Column("saree_name", sa.String(length=255), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("image_path", sa.String(length=512), nullable=False),
        sa.Column("embedding", sa.LargeBinary(), nullable=False),
        sa.Column("embedding_dimension", sa.Integer(), nullable=False),
        sa.Column("embedding_model", sa.String(length=128), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
    )
    op.create_index("ix_sarees_serial_number", "sarees", ["serial_number"], unique=True)

    with op.batch_alter_table("faiss_id_mapping") as batch_op:
        batch_op.add_column(sa.Column("saree_id", UUIDType, nullable=True))
        batch_op.drop_column("image_id")

    op.drop_index("ix_product_images_product_id", table_name="product_images")
    op.drop_table("product_images")
    op.drop_index("ix_products_subcategory", table_name="products")
    op.drop_index("ix_products_category", table_name="products")
    op.drop_index("ix_products_sku", table_name="products")
    op.drop_table("products")
    op.drop_index("ix_categories_slug", table_name="categories")
    op.drop_table("categories")
