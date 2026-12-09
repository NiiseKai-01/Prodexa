"""
ORM models for Prodexa.

The schema is deliberately category-agnostic:

* ``Product`` holds universal catalogue fields plus a flexible JSON
  ``attributes`` column, so category-specific properties never require
  new nullable columns.
* ``ProductImage`` owns the embedding. A product may have many images and
  therefore many vectors in the FAISS index.
* ``Category`` is an optional, data-driven metadata registry. Products
  store a free-form category slug, so a brand-new category never needs a
  code change or a schema migration.
* ``FaissIdMapping`` is the durable ``faiss_id <-> product_image_id``
  bridge. FAISS positions are not stable across removals, so this table
  (not the index itself) is the source of truth for identity.

No business logic belongs here — see ``app/services`` for that.
"""
import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    JSON,
    LargeBinary,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base

# JSONB on PostgreSQL (indexable, queryable) and plain JSON on SQLite so the
# lightweight demo keeps working without a PostgreSQL server.
JsonType = JSON().with_variant(JSONB, "postgresql")


class Category(Base):
    """
    Optional metadata for a product category.

    Categories are *data-driven examples*, not a closed enumeration: a
    product can be created with any category string. This table only
    describes known categories (display name, hierarchy, attribute
    definitions) for clients that want richer metadata.
    """

    __tablename__ = "categories"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    slug: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    parent_slug: Mapped[str | None] = mapped_column(String(64), nullable=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    attribute_definitions: Mapped[list[dict[str, Any]] | None] = mapped_column(
        JsonType, nullable=True
    )
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    def __repr__(self) -> str:
        return f"<Category slug={self.slug!r} name={self.name!r}>"


class Product(Base):
    """A universal catalogue product, independent of category."""

    __tablename__ = "products"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    sku: Mapped[str] = mapped_column(
        String(64),
        unique=True,
        nullable=False,
        index=True,
        comment="External/merchant product identifier; format is not category-specific",
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)

    category: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        default="uncategorized",
        index=True,
        comment="Free-form category slug, e.g. clothing, electronics, furniture",
    )
    subcategory: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    brand: Mapped[str | None] = mapped_column(String(128), nullable=True)

    attributes: Mapped[dict[str, Any]] = mapped_column(
        JsonType,
        nullable=False,
        default=dict,
        comment="Flexible, category-specific attributes (colour, material, storage, ...)",
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    images: Mapped[list["ProductImage"]] = relationship(
        back_populates="product",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="ProductImage.created_at",
    )

    def __repr__(self) -> str:
        return f"<Product id={self.id} sku={self.sku!r} name={self.name!r}>"


class ProductImage(Base):
    """
    A stored image belonging to a product, with its own embedding.

    Embeddings are per-image (not per-product) so a product can be
    represented by several visual angles/crops, each indexed separately
    in FAISS. The ``embedding`` column stores the L2-normalized float32
    vector as raw bytes and is the source of truth for index rebuilds.
    """

    __tablename__ = "product_images"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    product_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("products.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    image_path: Mapped[str] = mapped_column(
        String(512),
        nullable=False,
        comment="Storage key (relative path or object-storage key) for the image",
    )
    is_primary: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    embedding: Mapped[bytes] = mapped_column(
        LargeBinary,
        nullable=False,
        comment="L2-normalized embedding vector, serialized as raw float32 bytes",
    )
    embedding_dimension: Mapped[int] = mapped_column(Integer, nullable=False)
    embedding_model: Mapped[str] = mapped_column(String(128), nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    product: Mapped[Product] = relationship(back_populates="images")

    def __repr__(self) -> str:
        return f"<ProductImage id={self.id} product_id={self.product_id} path={self.image_path!r}>"


class FaissIdMapping(Base):
    """
    Durable mapping from a stable FAISS ID to a product image UUID.

    Kept in the relational database (transactional, concurrency-safe)
    rather than a flat JSON file. The optional JSON snapshot remains a
    convenience export only; this table is authoritative.
    """

    __tablename__ = "faiss_id_mapping"

    faiss_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    image_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("product_images.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    def __repr__(self) -> str:
        return f"<FaissIdMapping faiss_id={self.faiss_id} image_id={self.image_id}>"
