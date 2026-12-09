# Prodexa — Multi-Product Visual Recognition and Similarity Retrieval Platform

Prodexa is a modular, AI-powered product recognition backend. Applications can index products from **any category**, upload a query image, and retrieve visually similar catalogue items using deep-learning embeddings and vector similarity search.

It evolved from a saree-specific recommender, but the core engine, data model, API, and retrieval pipeline are now product-oriented and category-independent. Clothing and sarees remain one supported example category; footwear, electronics, furniture, accessories, home decor, beauty products, sports equipment, and entirely new categories use the same infrastructure.

For a deep technical explanation of image matching, see [RECOGNITION.md](RECOGNITION.md).

---

## 1. Problem statement

Visual product discovery should not require a separate recognition engine for every product type. Traditional implementations hardcode categories, garment-specific columns, and category-specific query logic, which makes expansion expensive.

Prodexa separates the universal infrastructure from category metadata:

- **Universal:** product identity, images, embeddings, vector indexing, similarity search, ranking, filtering, and retrieval.
- **Category-specific:** optional attribute definitions and validation hints.

Adding a category is a metadata change. It does not require changes to DINOv2, the embedding interface, FAISS, or the retrieval service.

---

## 2. Core capabilities

- Category-agnostic product catalogue with SKU, name, description, category, subcategory, brand, and flexible JSON attributes.
- Multiple images per product, each with its own embedding and FAISS vector.
- Visual similarity search by full product photo or cropped detail.
- Threshold filtering, top-K selection, category filtering, and attribute/metadata filtering.
- Best-match identification endpoint that is explicit about being similarity-based, not exact SKU classification.
- Stable FAISS ID mapping stored transactionally in the relational database.
- Full index rebuild and database/index consistency reporting.
- Data-driven category metadata with optional attribute definitions.
- Local storage abstraction ready for S3/R2/MinIO implementations.
- Demo mode with SQLite and a deterministic crop-tolerant embedding model; production mode with PostgreSQL and DINOv2.
- Legacy saree catalogue migration that preserves images, embeddings, and FAISS IDs.

---

## 3. Architecture overview

```text
                         PRODEXA
                            |
                  Product Management
                            |
                     Image Ingestion
                            |
                 Image Preprocessing
                            |
                   Embedding Engine
                 (BaseEmbeddingModel contract)
                            |
                    Vector Search (FAISS)
                            |
                  Product Retrieval
                            |
                 Metadata Enrichment
                            |
                    Ranked Results
```

The shared recognition engine never imports category-specific logic. Category metadata is optional and independently maintainable.

Recognition pipeline:

```text
Input Image
    -> Image Validation
    -> Decoding / RGB normalization / EXIF handling
    -> Embedding Model
    -> L2-Normalized Feature Vector
    -> FAISS Similarity Search
    -> Similarity Threshold + Candidate Filtering
    -> FAISS ID -> Product Image ID Mapping
    -> Relational Database Lookup
    -> Deduplicate multiple images per product
    -> Optional category/attribute filtering
    -> Ranked Products
```

---

## 4. Technology stack

| Component | Implementation |
|---|---|
| Backend | Python, FastAPI |
| ORM | SQLAlchemy 2.x |
| Validation | Pydantic v2 |
| Vector index | FAISS CPU (`IndexIDMap(IndexFlatIP)`) |
| Relational database | SQLite (demo), PostgreSQL (production) |
| Embedding model | DINOv2 `facebook/dinov2-base` |
| Demo embedding model | Crop-tolerant `MockEmbeddingModel` |
| Image processing | Pillow, NumPy |
| Frontend demo | HTML, CSS, JavaScript |
| Server | Uvicorn |
| Rate limiting | SlowAPI |
| Logging | structlog |
| Production infrastructure | Docker Compose, PostgreSQL, Redis service |

Redis is present in the Compose configuration as optional infrastructure for future background jobs (for example Celery-based rebuilds). The current request path does not depend on Redis.

---

## 5. Project structure

```text
saree-recognition-backend/            # historical repository name
├── run.sh                            # demo startup (API + frontend)
├── frontend/                         # generic product discovery demo
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   ├── products.json                 # demo metadata/sample crops (price overlay)
│   └── samples/                      # sample crop query images
├── data/
│   ├── products/                     # indexed product images
│   ├── crops/                        # cropped query images
│   └── manifest.json                 # category-independent demo manifest
├── backend/
│   ├── app/
│   │   ├── main.py                   # FastAPI app, CORS, static /images mount
│   │   ├── api/routes/               # health, products, recognition, categories, faiss_admin
│   │   ├── ai/                       # embedding contract, DINOv2, demo model, preprocessing
│   │   ├── categories/               # default category metadata
│   │   ├── services/                 # product, recognition, FAISS, category services
│   │   ├── database/                 # SQLAlchemy models and sessions
│   │   ├── schemas/                  # Pydantic API contracts
│   │   └── storage/                  # storage abstraction and local backend
│   ├── migrations/                   # Alembic migrations
│   ├── migrate_legacy.py             # safe saree -> Prodexa data migration
│   ├── tests/                        # integration/regression tests
│   ├── uploaded_images/              # stored product images
│   └── embeddings/                   # faiss.index (derived, rebuildable)
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── .env.example
```

---

## 6. Product and category data model

The universal product schema avoids category-specific columns:

```json
{
  "id": "uuid",
  "sku": "PRD-001",
  "name": "Product Name",
  "description": "Product description",
  "category": "clothing",
  "subcategory": "saree",
  "brand": "Brand Name",
  "attributes": {
    "color": "red",
    "material": "silk",
    "pattern": "traditional"
  },
  "images": [
    {
      "image_id": "uuid",
      "image_path": "stored-image-key",
      "is_primary": true
    }
  ],
  "embedding_dimension": 768,
  "embedding_model": "facebook/dinov2-base",
  "created_at": "timestamp",
  "updated_at": "timestamp"
}
```

Database entities:

| Table | Purpose |
|---|---|
| `products` | Universal product metadata + flexible JSON `attributes` |
| `product_images` | Multiple images per product; each row owns an embedding |
| `categories` | Optional category metadata registry (display name, hierarchy, attribute hints) |
| `faiss_id_mapping` | Durable `faiss_id -> product_image_id` mapping |

Key decisions:

- **Embeddings are per image.** A product with several images contributes several vectors and can match from any angle.
- **`attributes` is JSON** (JSONB on PostgreSQL, JSON on SQLite). Different categories can carry completely different fields.
- **Category and subcategory are free-form strings.** The `categories` table enriches known categories but does not restrict new ones.
- **Product creation never requires category-specific fields.** Category attribute definitions are advisory and optional.
- **FAISS remains a derived structure.** Image embeddings in the database are the source of truth for rebuilds.

Category metadata example:

```json
{
  "slug": "electronics",
  "name": "Electronics",
  "parent_slug": null,
  "description": "Phones, laptops, audio and other consumer electronics.",
  "attribute_definitions": [
    {"name": "color", "type": "string", "required": false},
    {"name": "storage", "type": "string", "required": false}
  ]
}
```

---

## 7. Embedding models

The embedding contract is `BaseEmbeddingModel` (`backend/app/ai/base_model.py`). Services and routes depend only on this interface.

```text
BaseEmbeddingModel
├── MockEmbeddingModel     # demo/test: crop-tolerant, no weights, 768-d
└── DinoV2EmbeddingModel   # production: facebook/dinov2-base, 768-d
```

- `get_active_embedding_model()` selects the model based on `APP_ENV`. `APP_ENV=test` selects the demo model; other environments select DINOv2.
- Both return L2-normalized float32 vectors, so FAISS inner product equals cosine similarity.
- DINOv2 uses `outputs.pooler_output` as the whole-image representation and runs in `torch.inference_mode()`.
- Model and FAISS service instances are process-wide singletons with thread-safe loading.
- The model is category-independent: no category-specific preprocessing or branching exists in the embedding engine.

The demo model combines foreground colour statistics, an RGB histogram, edge-orientation statistics, and RGB mean/std, then L2-normalizes the vector. It is deliberately crop-tolerant so a collar/fabric/hem crop can match its parent product. It is **not** a semantic object recognizer.

---

## 8. FAISS similarity search

- Index type: `IndexIDMap(IndexFlatIP)`.
- Vectors are L2-normalized before insertion, so inner product = cosine similarity.
- `IndexIDMap` allows removal of individual vectors by stable application-assigned ID.
- FAISS IDs are allocated from `faiss_id_mapping`; they are never positional index offsets.
- Search returns top-K candidates; the recognition service applies the similarity threshold and maps IDs back to images/products.
- Multiple images of the same product are deduplicated to one result, keeping the best-scoring image.
- Category and attribute filtering happen **after** visual retrieval, so filtering never changes embedding/vector semantics.
- `GET /api/v1/faiss/status` reports vectors vs. images and `in_sync`.
- `POST /api/v1/faiss/rebuild` regenerates the index and mappings from stored embeddings.

Visual similarity and metadata filtering are independent: two products from different categories may be visually similar, and callers can optionally restrict searches to selected categories.

---

## 9. Demo setup

```bash
./run.sh
```

Open:

- Frontend: <http://localhost:3000>
- Swagger API docs: <http://localhost:8000/docs>
- Health: <http://localhost:8000/api/v1/health>

`run.sh` performs these steps:

1. Creates `.venv/` if necessary.
2. Installs lightweight demo dependencies if missing.
3. Creates the SQLite schema in `backend/prodexa.db`.
4. Migrates legacy `backend/saree.db` data if present (idempotent; legacy file is preserved).
5. Starts the API on port 8000 and the static frontend on port 3000 (logs: `backend.log`, `frontend.log`).

Ports can be changed:

```bash
BACKEND_PORT=8001 FRONTEND_PORT=3001 ./run.sh
```

The demo uses:

- `APP_ENV=test`
- SQLite (`backend/prodexa.db`)
- `MockEmbeddingModel` (no GPU, no multi-gigabyte download)
- Local image storage and a local FAISS index

The demo catalogue contains 12 clothing products and 36 cropped query images. On this dataset, at least 29 of 36 crops return their parent product as the top match under the demo embedding model.

---

## 10. Production setup

Production uses PostgreSQL and DINOv2. Install the CPU-only PyTorch build first:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Set production configuration (see `.env.example`):

```bash
export APP_ENV=development
export DATABASE_URL='postgresql+psycopg2://prodexa_user:prodexa_pass@localhost:5432/prodexa_db'
export MODEL_NAME='facebook/dinov2-base'
export EMBEDDING_DIMENSION=768
export DEVICE=cpu
```

Create the schema:

```bash
cd backend
alembic upgrade head
# or, for a fresh database:
python - <<'PY'
from app.database.session import Base, engine
from app.database import models
Base.metadata.create_all(bind=engine)
PY
```

Run the API:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Or use Docker Compose:

```bash
docker compose up --build
```

Compose starts:

- `prodexa_postgres` — PostgreSQL 16
- `prodexa_redis` — Redis 7 (optional infrastructure, not used by the request path)
- `prodexa_backend` — FastAPI + DINOv2

---

## 11. Environment configuration

| Variable | Default | Purpose |
|---|---|---|
| `APP_NAME` | `Prodexa API` | API title |
| `APP_ENV` | `development` | `test` selects demo behavior |
| `DEBUG` | `true` | Verbose/console logging |
| `API_V1_PREFIX` | `/api/v1` | API route prefix |
| `DATABASE_URL` | PostgreSQL URL | Relational database |
| `STORAGE_BACKEND` | `local` | Storage implementation |
| `UPLOAD_DIR` | `uploaded_images` | Local image storage root |
| `MAX_UPLOAD_SIZE_MB` | `10` | Upload size limit |
| `ALLOWED_IMAGE_TYPES` | JPEG/PNG/WebP | Accepted MIME types |
| `MODEL_NAME` | `facebook/dinov2-base` | DINOv2 model identifier |
| `EMBEDDING_DIMENSION` | `768` | Expected vector dimension |
| `DEVICE` | `cpu` | Torch device |
| `FAISS_INDEX_PATH` | `embeddings/faiss.index` | Persisted FAISS index |
| `FAISS_MAPPING_PATH` | `embeddings/faiss_mapping.json` | Optional mapping export |
| `DEFAULT_TOP_K` | `5` | Default result count |
| `DEFAULT_SIMILARITY_THRESHOLD` | `0.75` | Default cosine threshold |
| `RECOGNITION_CANDIDATE_MULTIPLIER` | `5` | Extra candidates fetched before dedupe |
| `SEED_DEFAULT_CATEGORIES` | `true` | Seed optional category metadata |
| `CORS_ORIGINS` | `*` | Allowed browser origins |
| `RATE_LIMIT_PER_MINUTE` | `60` | Per-IP request limit |
| `SECRET_KEY` | demo value | Change in production |
| `REDIS_URL` | `redis://localhost:6379/0` | Optional future background jobs |

---

## 12. API endpoints

All routes are under `/api/v1`.

### Products

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/products` | Create product (multipart metadata + one or more images) |
| `GET` | `/products` | Paginated list; filters: `category`, `subcategory`, `q` |
| `GET` | `/products/{product_id}` | Get one product |
| `PATCH` | `/products/{product_id}` | Update universal metadata |
| `DELETE` | `/products/{product_id}` | Delete product, images, vectors, mappings, files |
| `POST` | `/products/bulk-upload` | Bulk create from parallel arrays |
| `POST` | `/products/{product_id}/images` | Add another image/embedding |
| `DELETE` | `/products/{product_id}/images/{image_id}` | Delete one image/vector |

### Recognition

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/recognition/search` | Visual similarity search with optional filters |
| `POST` | `/recognition/identify` | Best-match identification (similarity-based, honest threshold) |

### Categories

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/categories` | List category metadata |
| `POST` | `/categories` | Create/update category metadata |

### Administration and health

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | API, database, model and index status |
| `GET` | `/faiss/status` | Index/database sync status |
| `POST` | `/faiss/rebuild` | Rebuild index and mappings from stored embeddings |

### Example — create products in different categories

```bash
# Clothing
curl -X POST http://localhost:8000/api/v1/products \
  -F 'sku=CL-101' \
  -F 'name=Green Striped Cotton Shirt' \
  -F 'category=clothing' \
  -F 'subcategory=shirt' \
  -F 'attributes={"color":"green","pattern":"stripes","material":"cotton"}' \
  -F 'image=@data/products/CL-001.jpg;type=image/jpeg'

# Electronics
curl -X POST http://localhost:8000/api/v1/products \
  -F 'sku=EL-201' \
  -F 'name=Black Smartphone' \
  -F 'category=electronics' \
  -F 'subcategory=smartphone' \
  -F 'brand=Acme' \
  -F 'attributes={"color":"black","storage":"128gb"}' \
  -F 'image=@/path/to/phone.jpg;type=image/jpeg'
```

### Example — similarity search

```bash
curl -X POST 'http://localhost:8000/api/v1/recognition/search?top_k=5&similarity_threshold=0.5' \
  -F 'image=@data/crops/CL-001_fabric.jpg;type=image/jpeg'
```

Category filter (repeatable):

```bash
curl -X POST 'http://localhost:8000/api/v1/recognition/search?top_k=5&similarity_threshold=0.3&category=clothing&category=footwear' \
  -F 'image=@query.jpg;type=image/jpeg'
```

Attribute filter:

```bash
curl -X POST \
  'http://localhost:8000/api/v1/recognition/search?top_k=5&similarity_threshold=0.3&attributes=%7B%22color%22%3A%22red%22%7D' \
  -F 'image=@query.jpg;type=image/jpeg'
```

Search response shape:

```json
{
  "query_processed": true,
  "top_k": 5,
  "similarity_threshold": 0.5,
  "total_matches_found": 2,
  "applied_category_filters": [],
  "applied_attribute_filters": {},
  "matches": [
    {
      "product": {
        "id": "uuid",
        "sku": "PRD-001",
        "name": "Product Name",
        "category": "clothing",
        "subcategory": "saree",
        "description": "Product description",
        "images": [],
        "attributes": {}
      },
      "similarity_score": 0.98,
      "matched_image_id": "uuid"
    }
  ]
}
```

### Example — identification

```bash
curl -X POST 'http://localhost:8000/api/v1/recognition/identify?similarity_threshold=0.8' \
  -F 'image=@query.jpg;type=image/jpeg'
```

The response reports `identified`, `confidence`, `method: "visual_similarity"`, and a note that this is not a guarantee of exact product identity.

---

## 13. Dataset organization

```text
data/
├── products/       # 12 full clothing product images (indexed demo products)
├── crops/          # 36 crop query images (collar / fabric / hem)
└── manifest.json   # category-independent demo manifest
```

`data/manifest.json` and `frontend/products.json` use a generalized structure:

```json
{
  "dataset": "clothing-demo",
  "products": [
    {
      "sku": "CL-001",
      "name": "Red Striped Cotton Shirt",
      "description": "Red Striped Cotton Shirt",
      "category": "clothing",
      "subcategory": "shirts",
      "attributes": {"color": "red", "pattern": "stripes"},
      "price": 1299,
      "image": "products/CL-001.jpg",
      "crops": ["crops/CL-001_collar.jpg"]
    }
  ]
}
```

`price` is demo display metadata only; the backend product schema does not require price, colour, pattern, fabric, or any other category-specific field.

The existing clothing data is intentionally preserved as one valid example category. No other category is claimed to have been visually benchmarked merely because the platform can store it.

---

## 14. Testing

```bash
cd backend
pytest -q
```

The suite covers:

- Product creation across clothing, electronics, footwear, and furniture.
- Flexible category-specific attributes.
- Multiple product images and image deletion.
- Similarity search through the shared embedding pipeline.
- Category filtering and attribute filtering.
- Identification behavior and threshold reporting.
- FAISS/database synchronization and product deletion cleanup.
- Legacy saree database migration without losing embeddings or FAISS mappings.
- Regression of the bundled 36-crop demo matching (top-1 floor of 29/36).

Tests use SQLite, the deterministic demo embedding model, temporary storage, and a temporary FAISS index. They do not require PostgreSQL, Redis, or a GPU.

---

## 15. Backward compatibility and breaking changes

The migration from the saree-specific project preserves data safely:

- `backend/saree.db` is **not deleted**.
- `backend/migrate_legacy.py` copies products, image references, embedding bytes, and original FAISS IDs into `backend/prodexa.db`.
- If an existing SQLite database was created without Alembic, either use `migrate_legacy.py` (recommended for the demo) or stamp the legacy baseline first: `cd backend && alembic stamp b615db081b59 && alembic upgrade head`.
- The FAISS index is left in place because the demo embedding dimension and IDs are preserved.
- `data/clothes/` was renamed to `data/products/`; `data/manifest.json` was converted to the generalized format.
- Legacy credentials/service names in Docker changed from `saree_*` to `prodexa_*`. Existing deployments should update their environment variables and Compose volumes.
- **Breaking API change:** `/api/v1/sarees` and `/api/v1/recognize` are replaced by `/api/v1/products` and `/api/v1/recognition/search`. Response objects now use `product` instead of `saree`, `sku` instead of `serial_number`, and `name` instead of `saree_name`.
- After migration, existing records remain searchable. If you change the embedding model or dimension, run `POST /api/v1/faiss/rebuild` (rows with mismatched dimensions are skipped) and re-embed the affected images.

---

## 16. Resetting the demo

Stop the servers, then remove runtime data:

```bash
rm -f backend/prodexa.db \
      backend/embeddings/faiss.index \
      backend/embeddings/faiss_mapping.json
rm -f backend/uploaded_images/*
```

Run `./run.sh` again. If `backend/saree.db` still exists, the legacy migration will repopulate the 12 demo products. To start completely empty, also move or remove `backend/saree.db`.

---

## 17. Future extensibility

The architecture supports, without rewriting retrieval infrastructure:

- Additional embedding backbones (CLIP, other vision transformers, category-specialized models) by implementing `BaseEmbeddingModel`.
- Object-storage backends by implementing `BaseStorageBackend`.
- Approximate FAISS indexes while keeping the stable ID mapping contract.
- Background rebuilds via Celery/Redis.
- Richer category attribute validation derived from `categories.attribute_definitions`.
- Exact SKU identification as a separate future capability, distinct from the current similarity-based `/recognition/identify`.

The guiding rule remains: **a new product category is introduced through product metadata and optional category configuration, never by modifying the shared recognition engine.**
