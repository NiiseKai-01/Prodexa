"""
Product catalogue routes: create, list, get, update, delete, bulk-upload
and image management.

All fields are category-independent. ``category``/``subcategory`` are
free-form strings and ``attributes`` is a JSON object, so a new product
category needs no route or schema change.
"""
import json
import uuid

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from sqlalchemy.orm import Session

from app.ai.base_model import BaseEmbeddingModel
from app.ai.preprocessing import load_image_from_bytes, validate_image_dimensions
from app.api.dependencies import (
    get_db,
    get_embedding_model_dependency,
    get_faiss_service_dependency,
    get_storage_dependency,
)
from app.api.upload_validation import read_and_validate_upload
from app.core.exceptions import ProdexaAppException
from app.core.logging import get_logger
from app.schemas.product import (
    BulkUploadItemResult,
    BulkUploadResponse,
    ProductImageResponse,
    ProductListResponse,
    ProductResponse,
    ProductUpdate,
)
from app.services import product_service
from app.services.faiss_service import FaissIndexService
from app.storage.base_storage import BaseStorageBackend

router = APIRouter(prefix="/products", tags=["products"])
logger = get_logger("api.products")


def _parse_attributes(raw: str | None) -> dict:
    if raw is None or raw.strip() == "":
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ProdexaAppException(f"'attributes' must be valid JSON: {exc}", status_code=400) from exc
    if not isinstance(parsed, dict):
        raise ProdexaAppException("'attributes' must be a JSON object.", status_code=400)
    return parsed


def _collect_images(image: UploadFile | None, images: list[UploadFile] | None) -> list[UploadFile]:
    collected: list[UploadFile] = []
    if image is not None:
        collected.append(image)
    if images:
        collected.extend(images)
    return collected


async def _prepare_image(file: UploadFile) -> dict:
    image_bytes = await read_and_validate_upload(file)
    pil_image = load_image_from_bytes(image_bytes)
    validate_image_dimensions(pil_image)
    return {
        "image_bytes": image_bytes,
        "original_filename": file.filename or "upload",
        "pil_image": pil_image,
    }


@router.post("", response_model=ProductResponse, status_code=201)
async def create_product(
    sku: str = Form(...),
    name: str = Form(...),
    description: str | None = Form(default=None),
    category: str = Form(default="uncategorized"),
    subcategory: str | None = Form(default=None),
    brand: str | None = Form(default=None),
    attributes: str | None = Form(default=None, description="JSON object of category-specific attributes"),
    image: UploadFile | None = File(default=None),
    images: list[UploadFile] | None = File(default=None),
    db: Session = Depends(get_db),
    embedding_model: BaseEmbeddingModel = Depends(get_embedding_model_dependency),
    faiss_service: FaissIndexService = Depends(get_faiss_service_dependency),
    storage: BaseStorageBackend = Depends(get_storage_dependency),
):
    """Create a product from metadata plus one or more image files."""
    files = _collect_images(image, images)
    if not files:
        from app.core.exceptions import MissingImageError

        raise MissingImageError()

    prepared = [await _prepare_image(file) for file in files]
    product, _faiss_ids, _embeddings = product_service.create_product(
        db,
        sku=sku,
        name=name,
        description=description,
        category=category,
        subcategory=subcategory,
        brand=brand,
        attributes=_parse_attributes(attributes),
        images=prepared,
        embedding_model=embedding_model,
        storage=storage,
        faiss_service=faiss_service,
    )
    return ProductResponse.from_product(product)


@router.get("", response_model=ProductListResponse)
def list_products(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    category: str | None = Query(default=None),
    subcategory: str | None = Query(default=None),
    q: str | None = Query(default=None, description="Case-insensitive name/SKU search"),
    db: Session = Depends(get_db),
):
    """List products, paginated and optionally filtered."""
    items, total = product_service.list_products(
        db,
        page=page,
        page_size=page_size,
        category=category,
        subcategory=subcategory,
        query=q,
    )
    return ProductListResponse(
        total=total,
        page=page,
        page_size=page_size,
        items=[ProductResponse.from_product(item) for item in items],
    )


@router.post("/bulk-upload", response_model=BulkUploadResponse)
async def bulk_upload_products(
    skus: list[str] = Form(...),
    names: list[str] = Form(...),
    categories: list[str] | None = Form(default=None),
    subcategories: list[str] | None = Form(default=None),
    brands: list[str] | None = Form(default=None),
    attributes: list[str] | None = Form(default=None),
    images: list[UploadFile] = File(...),
    db: Session = Depends(get_db),
    embedding_model: BaseEmbeddingModel = Depends(get_embedding_model_dependency),
    faiss_service: FaissIndexService = Depends(get_faiss_service_dependency),
    storage: BaseStorageBackend = Depends(get_storage_dependency),
):
    """
    Bulk-create products from parallel arrays.

    ``skus[i]``, ``names[i]`` and ``images[i]`` describe the same product.
    Optional arrays (categories, subcategories, brands, attributes) must
    have the same length when provided. Each item is validated and
    persisted independently; FAISS is written once at the end of the batch.
    """
    total_submitted = len(images)

    def _length_ok(value: list | None) -> bool:
        return value is None or len(value) == total_submitted

    if not (len(skus) == len(names) == total_submitted):
        return BulkUploadResponse(
            total_submitted=total_submitted,
            total_succeeded=0,
            total_failed=total_submitted,
            results=[
                BulkUploadItemResult(
                    filename=img.filename or "unknown",
                    success=False,
                    error="skus, names and images arrays must be the same length",
                )
                for img in images
            ],
        )

    if not all(_length_ok(value) for value in (categories, subcategories, brands, attributes)):
        return BulkUploadResponse(
            total_submitted=total_submitted,
            total_succeeded=0,
            total_failed=total_submitted,
            results=[
                BulkUploadItemResult(
                    filename=img.filename or "unknown",
                    success=False,
                    error="Optional arrays must match the number of images",
                )
                for img in images
            ],
        )

    prepared_items: list[dict] = []
    early_failures: list[BulkUploadItemResult] = []

    for index, image in enumerate(images):
        filename = image.filename or "unknown"
        try:
            image_data = await _prepare_image(image)
            prepared_items.append(
                {
                    "sku": skus[index],
                    "name": names[index],
                    "description": None,
                    "category": (categories[index] if categories else "uncategorized"),
                    "subcategory": subcategories[index] if subcategories else None,
                    "brand": brands[index] if brands else None,
                    "attributes": _parse_attributes(attributes[index] if attributes else None),
                    "image_bytes": image_data["image_bytes"],
                    "original_filename": image_data["original_filename"],
                    "pil_image": image_data["pil_image"],
                }
            )
        except Exception as exc:
            early_failures.append(
                BulkUploadItemResult(filename=filename, success=False, error=str(exc))
            )

    batch_results = product_service.create_products_bulk(
        db,
        items=prepared_items,
        embedding_model=embedding_model,
        storage=storage,
        faiss_service=faiss_service,
    )

    results: list[BulkUploadItemResult] = list(early_failures)
    for item, result in zip(prepared_items, batch_results):
        if result["success"]:
            product = result["product"]
            results.append(
                BulkUploadItemResult(
                    filename=item["original_filename"],
                    success=True,
                    product_id=product.id,
                    sku=product.sku,
                )
            )
        else:
            results.append(
                BulkUploadItemResult(
                    filename=result["filename"], success=False, error=result["error"]
                )
            )

    succeeded = sum(1 for result in results if result.success)
    return BulkUploadResponse(
        total_submitted=total_submitted,
        total_succeeded=succeeded,
        total_failed=total_submitted - succeeded,
        results=results,
    )


@router.get("/{product_id}", response_model=ProductResponse)
def get_product(product_id: uuid.UUID, db: Session = Depends(get_db)):
    """Fetch a single product by ID."""
    return ProductResponse.from_product(product_service.get_product_by_id(db, product_id))


@router.patch("/{product_id}", response_model=ProductResponse)
def update_product(product_id: uuid.UUID, payload: ProductUpdate, db: Session = Depends(get_db)):
    """Update a product's universal metadata (name, description, category, attributes, ...)."""
    product = product_service.update_product(
        db, product_id, updates=payload.model_dump(exclude_unset=True)
    )
    return ProductResponse.from_product(product)


@router.delete("/{product_id}", status_code=204)
def delete_product(
    product_id: uuid.UUID,
    db: Session = Depends(get_db),
    faiss_service: FaissIndexService = Depends(get_faiss_service_dependency),
    storage: BaseStorageBackend = Depends(get_storage_dependency),
):
    """Delete a product and all of its images, embeddings, vectors and files."""
    product_service.delete_product(
        db, product_id, storage=storage, faiss_service=faiss_service
    )
    return None


@router.post("/{product_id}/images", response_model=ProductImageResponse, status_code=201)
async def add_product_image(
    product_id: uuid.UUID,
    image: UploadFile = File(...),
    is_primary: bool = Form(default=False),
    db: Session = Depends(get_db),
    embedding_model: BaseEmbeddingModel = Depends(get_embedding_model_dependency),
    faiss_service: FaissIndexService = Depends(get_faiss_service_dependency),
    storage: BaseStorageBackend = Depends(get_storage_dependency),
):
    """Add another image (and embedding/vector) to an existing product."""
    prepared = await _prepare_image(image)
    product_image = product_service.add_product_image(
        db,
        product_id,
        image_bytes=prepared["image_bytes"],
        original_filename=prepared["original_filename"],
        pil_image=prepared["pil_image"],
        embedding_model=embedding_model,
        storage=storage,
        faiss_service=faiss_service,
        is_primary=is_primary,
    )
    return ProductImageResponse(
        image_id=product_image.id,
        image_path=product_image.image_path,
        is_primary=product_image.is_primary,
    )


@router.delete("/{product_id}/images/{image_id}", status_code=204)
def delete_product_image(
    product_id: uuid.UUID,
    image_id: uuid.UUID,
    db: Session = Depends(get_db),
    faiss_service: FaissIndexService = Depends(get_faiss_service_dependency),
    storage: BaseStorageBackend = Depends(get_storage_dependency),
):
    """Delete one image, its embedding, FAISS vector, mapping and stored file."""
    product_service.delete_product_image(
        db, product_id, image_id, storage=storage, faiss_service=faiss_service
    )
    return None
