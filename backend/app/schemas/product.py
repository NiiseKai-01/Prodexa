"""
Pydantic schemas (API contracts) for Prodexa.

These define the shape of every request/response body. Keeping them
separate from the ORM models lets the public API evolve independently of
the database schema.

All product schemas are category-agnostic: category/subcategory are
strings and ``attributes`` is an open dictionary, so a new product type
never requires a schema change.
"""
import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Product images
# ---------------------------------------------------------------------------

class ProductImageResponse(BaseModel):
    """A stored product image (embedding vectors are never exposed)."""

    model_config = ConfigDict(from_attributes=True)

    image_id: uuid.UUID
    image_path: str
    is_primary: bool


# ---------------------------------------------------------------------------
# Products
# ---------------------------------------------------------------------------

class ProductBase(BaseModel):
    """Universal product fields, independent of any category."""

    sku: str = Field(
        ...,
        min_length=1,
        max_length=64,
        description="Merchant product identifier. The format is not category-specific.",
        examples=["PRD-001"],
    )
    name: str = Field(..., min_length=1, max_length=255, examples=["Product Name"])
    description: str | None = Field(default=None, max_length=5000)
    category: str = Field(
        default="uncategorized",
        min_length=1,
        max_length=64,
        description="Free-form category slug, e.g. clothing, electronics, furniture.",
        examples=["clothing"],
    )
    subcategory: str | None = Field(default=None, max_length=64, examples=["saree"])
    brand: str | None = Field(default=None, max_length=128)
    attributes: dict[str, Any] = Field(
        default_factory=dict,
        description="Flexible category-specific attributes (colour, material, storage, ...).",
        examples=[{"color": "red", "material": "silk", "pattern": "traditional"}],
    )


class ProductCreate(ProductBase):
    """
    JSON representation of product metadata.

    The HTTP create endpoint accepts the same fields as multipart form
    data alongside one or more image files; ``attributes`` is sent as a
    JSON-encoded string in that multipart form.
    """


class ProductUpdate(BaseModel):
    """Partial product metadata update (image changes use the image endpoints)."""

    name: str | None = Field(default=None, min_length=1, max_length=255)
    description: str | None = Field(default=None, max_length=5000)
    category: str | None = Field(default=None, min_length=1, max_length=64)
    subcategory: str | None = Field(default=None, max_length=64)
    brand: str | None = Field(default=None, max_length=128)
    attributes: dict[str, Any] | None = None


class ProductResponse(ProductBase):
    """Response schema for a single product."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    images: list[ProductImageResponse] = Field(default_factory=list)
    embedding_dimension: int | None = Field(
        default=None,
        description="Dimension of the primary image embedding, if the product has images.",
    )
    embedding_model: str | None = Field(
        default=None,
        description="Embedding model used for the primary image, if available.",
    )
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_product(cls, product) -> "ProductResponse":
        """Build a response from a Product ORM object, deriving image metadata."""
        images = sorted(
            product.images,
            key=lambda img: (not img.is_primary, img.created_at),
        )
        primary = images[0] if images else None
        return cls(
            id=product.id,
            sku=product.sku,
            name=product.name,
            description=product.description,
            category=product.category,
            subcategory=product.subcategory,
            brand=product.brand,
            attributes=product.attributes or {},
            images=[
                ProductImageResponse(
                    image_id=img.id,
                    image_path=img.image_path,
                    is_primary=img.is_primary,
                )
                for img in images
            ],
            embedding_dimension=primary.embedding_dimension if primary else None,
            embedding_model=primary.embedding_model if primary else None,
            created_at=product.created_at,
            updated_at=product.updated_at,
        )


class ProductListResponse(BaseModel):
    """Paginated list of products."""

    total: int
    page: int
    page_size: int
    items: list[ProductResponse]


# ---------------------------------------------------------------------------
# Categories
# ---------------------------------------------------------------------------

class AttributeDefinition(BaseModel):
    """Optional description of one category attribute."""

    name: str
    type: str = "string"
    required: bool = False
    description: str | None = None
    allowed_values: list[str] | None = None


class CategoryCreate(BaseModel):
    """Create or replace a category metadata record."""

    slug: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=128)
    parent_slug: str | None = Field(default=None, max_length=64)
    description: str | None = None
    attribute_definitions: list[AttributeDefinition] | None = None
    is_active: bool = True


class CategoryResponse(BaseModel):
    """A data-driven product category definition."""

    model_config = ConfigDict(from_attributes=True)

    slug: str
    name: str
    parent_slug: str | None = None
    description: str | None = None
    attribute_definitions: list[AttributeDefinition] | None = None
    is_active: bool = True


class CategoryListResponse(BaseModel):
    total: int
    items: list[CategoryResponse]


# ---------------------------------------------------------------------------
# Recognition / search
# ---------------------------------------------------------------------------

class ProductMatch(BaseModel):
    """A single search result: a product plus its similarity to the query image."""

    product: ProductResponse
    similarity_score: float = Field(
        ...,
        ge=-1.0,
        le=1.0,
        description="Cosine similarity; higher is more visually similar.",
    )
    matched_image_id: uuid.UUID | None = Field(
        default=None, description="The product image whose vector produced this match."
    )


class RecognitionResponse(BaseModel):
    """Response schema for POST /recognition/search."""

    query_processed: bool = True
    top_k: int
    similarity_threshold: float
    total_matches_found: int = Field(
        ...,
        description="Number of unique products that passed the threshold/filters before truncation to top_k.",
    )
    applied_category_filters: list[str] = Field(default_factory=list)
    applied_attribute_filters: dict[str, Any] = Field(default_factory=dict)
    matches: list[ProductMatch]


class IdentificationResponse(BaseModel):
    """
    Response schema for POST /recognition/identify.

    Identification is explicitly similarity-based, not a claim of exact
    SKU recognition: ``identified`` is true only when the best match is
    at or above the requested threshold.
    """

    query_processed: bool = True
    identified: bool
    method: str = "visual_similarity"
    confidence: float
    similarity_threshold: float
    product: ProductResponse | None = None
    similarity_score: float | None = None
    matched_image_id: uuid.UUID | None = None
    note: str = (
        "Identification is a best-match visual similarity result, not a guarantee "
        "of exact product identity."
    )


# ---------------------------------------------------------------------------
# Bulk upload
# ---------------------------------------------------------------------------

class BulkUploadItemResult(BaseModel):
    """Outcome for a single file within a bulk upload batch."""

    filename: str
    success: bool
    product_id: uuid.UUID | None = None
    sku: str | None = None
    error: str | None = None


class BulkUploadResponse(BaseModel):
    """Response schema for POST /products/bulk-upload."""

    total_submitted: int
    total_succeeded: int
    total_failed: int
    results: list[BulkUploadItemResult]


# ---------------------------------------------------------------------------
# FAISS admin
# ---------------------------------------------------------------------------

class FaissRebuildResponse(BaseModel):
    """Response schema for POST /faiss/rebuild."""

    status: str
    total_vectors_indexed: int
    index_type: str
    embedding_dimension: int
    duration_seconds: float


class FaissStatusResponse(BaseModel):
    """Response schema for GET /faiss/status."""

    index_exists: bool
    total_vectors: int
    total_products_in_db: int
    total_images_in_db: int
    in_sync: bool
    index_type: str
    embedding_dimension: int


# ---------------------------------------------------------------------------
# Health / misc
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    """Response schema for GET /health."""

    status: str
    app_name: str
    app_env: str
    model_loaded: bool
    faiss_index_loaded: bool
    database_connected: bool


class ErrorResponse(BaseModel):
    """Standard error response shape returned by the global exception handler."""

    error: str
    detail: str
    status_code: int
