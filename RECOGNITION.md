# Prodexa Recognition Logic

This document explains how visual product recognition works end to end in Prodexa, from an uploaded image to the ranked product list returned by the API and displayed by the demo frontend.

## 1. Overview

Recognition is **visual similarity search**, not a text query and not a supervised product classifier. Every indexed product image is converted into a numeric embedding. A query image is converted with the same model, and FAISS finds the stored vectors closest to it. Those vectors are translated back into product-image and product records, filtered, deduplicated, and returned with similarity scores.

```text
query image
  -> upload validation
  -> decoding / RGB normalization
  -> embedding model (same model used at index time)
  -> FAISS top-K nearest-neighbour search
  -> similarity threshold filter
  -> FAISS id -> product image id mapping
  -> relational database lookup
  -> optional category/attribute filters
  -> deduplicate multiple images of one product
  -> ranked products + similarity scores
```

The pipeline is independent of product category. Category-specific metadata only participates in post-retrieval filtering; it never changes the embedding engine or vector metric.

---

## 2. Indexing a product (write path)

Entry points:

- `POST /api/v1/products` (one or more images at creation)
- `POST /api/v1/products/{product_id}/images` (add an image later)
- `POST /api/v1/products/bulk-upload` (batched create)

Core implementation: `backend/app/services/product_service.py`.

### 2.1 Validation and decoding

1. Multipart upload is validated in `backend/app/api/upload_validation.py`:
   - a filename is required;
   - content type must be one of `image/jpeg`, `image/png`, `image/webp`;
   - the file must be non-empty and within `MAX_UPLOAD_SIZE_MB` (10 MB by default).
2. `load_image_from_bytes` in `backend/app/ai/preprocessing.py` decodes with Pillow, applies EXIF orientation, converts to RGB, and force-loads pixels so corrupt/truncated files fail early.
3. `validate_image_dimensions` rejects images smaller than 32×32 or larger than 8000×8000 pixels.

### 2.2 Embeddings

- The active `BaseEmbeddingModel` produces L2-normalized float32 vectors of length `EMBEDDING_DIMENSION` (768 in the default configuration).
- Batch creation uses `generate_embeddings_batch` when available.
- **Each image owns its own embedding.** A product with multiple images contributes multiple vectors to FAISS.

### 2.3 Persistence order

For each product:

1. Generate embeddings for every supplied image.
2. Save image files through the storage backend. Only the relative storage key is written to the database.
3. Insert `Product`, `ProductImage`, and `FaissIdMapping` rows in one transaction.
4. Add the vectors to FAISS under their allocated stable IDs.
5. Persist the FAISS index to disk.

If anything fails before the database commit, saved files are cleaned up. If the database commit succeeds but the FAISS write fails, the request still succeeds because the database is the source of truth; the drift is logged and can be repaired with `POST /api/v1/faiss/rebuild`.

Bulk upload follows the same sequence per item but calls `add_batch()` and `save()` once for the whole batch.

### 2.4 Stable FAISS IDs

FAISS positional offsets are not durable: they shift and can be reused when vectors are removed. Prodexa therefore allocates application-assigned integer IDs through `backend/app/services/faiss_mapping_service.py`.

- The mapping table `faiss_id_mapping` stores `faiss_id -> product_image_id`.
- IDs are allocated from a process-wide monotonic counter seeded from the database's current maximum, so a restart never reuses an ID that is still referenced.
- The mapping row is committed atomically with the product/image rows.

---

## 3. Querying (read path)

Entry point: `POST /api/v1/recognition/search`.

Core implementation: `search_similar_products` in `backend/app/services/recognition_service.py`.

1. **Validate and decode.** The query image goes through the same validation and RGB decoding as an indexed image.
2. **Embed.** The active model generates one L2-normalized query vector.
3. **Choose candidate count.**
   - Without filters, fetch `top_k × RECOGNITION_CANDIDATE_MULTIPLIER` candidates (capped at the index size), because several images can belong to the same product.
   - With category or attribute filters, fetch all index vectors, since filters may exclude many candidates.
4. **Search.** `FaissIndexService.search` in `backend/app/services/faiss_service.py` runs an exact inner-product search. If the index is empty it returns empty arrays; missing neighbours are represented by FAISS ID `-1`.
5. **Threshold.** Candidates with ID `-1` or a score below `similarity_threshold` are dropped.
6. **Resolve image IDs.** Surviving FAISS IDs are batch-mapped to product-image UUIDs in one query against `faiss_id_mapping`.
7. **Load products.** Product images and their products are loaded with eager relationship loading. Missing mappings/images are logged and skipped rather than crashing the request.
8. **Filter.** Category filters match either `product.category` or `product.subcategory` (case-insensitive). Attribute filters require a subset match against the product's flexible `attributes` JSON. String comparisons are case-insensitive.
9. **Deduplicate.** If multiple images of the same product pass, only the best-scoring image is kept, so a product appears once in the results.
10. **Rank and truncate.** Results stay in descending similarity order and are truncated to `top_k`. `total_matches_found` records the number of unique products that passed filters before truncation.

### Query parameters

| Parameter | Default | Range | Meaning |
|---|---|---|---|
| `top_k` | `DEFAULT_TOP_K` (5) | 1–50 | Maximum products returned |
| `similarity_threshold` | `DEFAULT_SIMILARITY_THRESHOLD` (0.75) | -1–1 | Minimum cosine similarity |
| `category` | none | repeatable | Restrict to category/subcategory slug(s) |
| `attributes` | none | JSON object | Metadata filters, e.g. `{"color":"red"}` |

The demo frontend sends `top_k=6` and `similarity_threshold=0.5` by default, with optional category restriction.

---

## 4. Similarity math

Every embedding is L2-normalized (`backend/app/ai/preprocessing.py`). The index is:

```text
IndexIDMap(IndexFlatIP)
```

`IndexFlatIP` computes inner products. For unit-length vectors, the inner product **is** cosine similarity:

```text
similarity = dot(normalize(query_vector), normalize(product_vector))
```

Higher means more visually similar. `1.0` is identical content under the embedding model, `0` is unrelated, and negative values are possible in principle. Search is exact (no approximate index), so results are deterministic for a fixed index and model.

Scores are clamped into `[-1, 1]` in API responses because float32 arithmetic can produce values such as `1.0000001` for identical vectors.

---

## 5. Embedding models

The model is selected once per process by `get_active_embedding_model()` in `backend/app/ai/model_factory.py`. Both implementations satisfy `BaseEmbeddingModel` and return L2-normalized float32 vectors, so the retrieval pipeline is unchanged when the model is swapped.

### 5.1 Demo model (`APP_ENV=test`) — used by `run.sh`

`MockEmbeddingModel` in `backend/app/ai/mock_model.py` needs no weights, GPU, or network download. It is designed so cropped product details still match their parent product:

1. Resize the image to 96×96.
2. Estimate the plain photo background from the four corners and ignore pixels within a colour distance of 22. This removes studio backdrops from full product shots.
3. Build a 27-bin coarse RGB colour histogram (3 levels per channel).
4. Build an 8-bin edge-orientation histogram weighted by gradient magnitude, capturing pattern direction such as stripes and checks.
5. Add mean and standard deviation of foreground RGB channels.
6. Concatenate colour + 0.5×texture + 0.5×mean + 0.5×std, pad to 768 dimensions, and L2-normalize.

Because these are global statistics rather than a pixel hash, a fabric/collar/hem crop has a vector close to the full product photo. With the bundled sample data, the regression test enforces a floor of 29 of 36 crops returning the correct product as top match.

Limitations: this is not a semantic object recognizer. Very small or motif-dominated crops can skew colour statistics, and products sharing similar palettes can be confused.

### 5.2 Production model (`APP_ENV=development`)

`DinoV2EmbeddingModel` in `backend/app/ai/dinov2_model.py` loads `facebook/dinov2-base` through HuggingFace `transformers`.

- Inference runs in `torch.inference_mode()` on CPU by default.
- `outputs.pooler_output` (the pooled CLS representation) is used as the whole-image embedding.
- Model and processor are process-wide singletons with thread-safe, idempotent loading.
- If the actual model hidden size differs from the configured dimension, the model warns and adopts the real dimension.
- This path requires `torch`, `torchvision`, `transformers`, and PostgreSQL as described in the README.

**Important:** all images in one index must use the same embedding model and dimension. If you change the model, rebuild the index (`POST /api/v1/faiss/rebuild`); rows whose stored dimension does not match are skipped. Re-embed images if the semantic vector space changed.

---

## 6. FAISS index administration

`backend/app/services/faiss_service.py` wraps the index behind a thread-safe service:

- `add` / `add_batch` insert vectors under stable IDs.
- `remove` / `remove_batch` delete vectors by ID.
- `search` performs exact top-K retrieval.
- `save` persists the index to `FAISS_INDEX_PATH`.
- `reset` creates a fresh empty index.

`GET /api/v1/faiss/status` reports:

- `total_vectors` in the index;
- `total_images_in_db` (the vector source of truth);
- `total_products_in_db`;
- `in_sync` (index vector count equals image count);
- index type and embedding dimension.

`POST /api/v1/faiss/rebuild`:

1. Reads every `ProductImage.embedding` from the database.
2. Clears the mapping table and resets the ID counter.
3. Allocates new stable IDs and inserts all vectors into a fresh index.
4. Writes the new index to disk only after success, so a failed rebuild leaves the previous on-disk index untouched.

The index file is derived and rebuildable. Product/image rows and their stored embedding bytes are authoritative.

---

## 7. Product identification (`/recognition/identify`)

Prodexa does **not** claim exact SKU-level recognition from the similarity model. The identify endpoint is explicit:

- It performs the same visual search with `top_k=1` and returns the best candidate.
- `identified` is `true` only when the best similarity meets the caller's threshold.
- The response includes `method: "visual_similarity"`, the confidence (clamped similarity), the threshold, and a note stating that this is not a guarantee of exact product identity.
- A best candidate may be returned even when `identified` is false, allowing clients to decide how to present a low-confidence result.

This distinction avoids presenting similarity search as a classifier or exact identifier it is not.

---

## 8. Response format

```json
{
  "query_processed": true,
  "top_k": 6,
  "similarity_threshold": 0.5,
  "total_matches_found": 3,
  "applied_category_filters": ["clothing"],
  "applied_attribute_filters": {"color": "red"},
  "matches": [
    {
      "product": {
        "id": "0c9f...",
        "sku": "CL-003",
        "name": "Pink Floral Summer Dress",
        "description": "Pink Floral Summer Dress",
        "category": "clothing",
        "subcategory": "dresses",
        "brand": null,
        "attributes": {"color": "pink", "pattern": "floral"},
        "images": [
          {
            "image_id": "uuid",
            "image_path": "46a4381966684c1fa5e13d3671b6e366.jpg",
            "is_primary": true
          }
        ],
        "embedding_dimension": 768,
        "embedding_model": "mock-embedding-model",
        "created_at": "...",
        "updated_at": "..."
      },
      "similarity_score": 0.98,
      "matched_image_id": "uuid"
    }
  ]
}
```

`image_path` is a storage key; retrieve the image at `GET /images/{image_path}` on the API origin. Raw embedding vectors are never exposed in normal API responses.

---

## 9. Frontend behavior

- **Browse products** loads `GET /api/v1/products` and displays category/subcategory, brand, and dynamic attributes. It does not assume colour, fabric, pattern, or price exists.
- **Category chips** and the search category selector are built from catalogue/category data, not a hardcoded category list.
- **Find similar** sends the chosen file as multipart `image` plus `top_k`, `similarity_threshold`, and optional `category` to `/api/v1/recognition/search`.
- Match cards show the product, dynamic attributes, optional demo price overlay, and a match percentage.
- Sample crops are fetched from `frontend/samples/` and submitted as query files.
- The "Find similar" button on a product card downloads that product's primary image and uses it as the query.
- The demo bag is a UI-only interaction. There is no checkout backend, and the UI says so.
- A health chip polls `/api/v1/health` for API/database/model/index status.

---

## 10. Consistency and failure handling

- **Create:** database commit precedes FAISS indexing. A FAISS failure is logged; the DB remains authoritative and `/faiss/rebuild` repairs drift.
- **Bulk create:** one FAISS write per batch, not per item.
- **Delete product:** remove all its vectors, delete mapping/product/image rows in one transaction, then delete stored files. Files are last, so failure leaves an orphaned file rather than a dangling DB reference.
- **Delete image:** remove its vector and mapping, delete the image row, promote another image to primary if needed, then delete the file.
- **Mapping drift:** if FAISS references a missing mapping/image, the recognition service logs and skips it instead of failing the request.
- **Dimension mismatch:** rebuild skips rows whose embedding dimension does not match the index.
- **Domain errors** (bad image, duplicate SKU, missing product/image, FAISS errors) are translated to JSON with `error`, `detail`, and `status_code` by `backend/app/api/exception_handlers.py`. Unexpected errors return a generic 500 and are logged server-side.
- A global rate limit of `RATE_LIMIT_PER_MINUTE` (60) requests per client IP per minute applies to all routes, including recognition.

---

## 11. Accuracy claims and limitations

- The platform can **store, index, and retrieve** products from arbitrary categories. That is not the same as having benchmarked recognition accuracy for every category.
- The bundled numerical crop-matching result (29+/36) applies only to the bundled clothing demo dataset under the demo embedding model.
- Cross-category visual similarity is allowed by design. Category filters are optional retrieval constraints, not assumptions baked into the embedding engine.
- `/recognition/identify` is similarity-based best-match retrieval, not exact product classification.
- Changing embedding models changes the vector space; existing vectors must be regenerated for meaningful comparisons.
