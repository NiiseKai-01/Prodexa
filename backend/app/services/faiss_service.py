"""
FAISS index service.

Wraps a FAISS IndexIDMap(IndexFlatIP) so that:
  - similarity search is cosine similarity (vectors are L2-normalized
    before insertion, so inner product == cosine similarity)
  - individual vectors can be removed by ID (plain IndexFlatIP does NOT
    support removal; IndexIDMap wraps any index and adds remove_ids)

FAISS IDs are stable, application-assigned integers (not the index's
internal positional order), sourced from the `faiss_id_mapping` table
in PostgreSQL — the transactional source of truth. This avoids the
corruption risk of a flat JSON mapping file under concurrent writes.

The index itself is persisted to disk (FAISS_INDEX_PATH) and reloaded
on startup; the /faiss/rebuild endpoint can fully regenerate it from
the `product_images` table if it's ever lost or drifts out of sync.
"""
import threading
from pathlib import Path

import faiss
import numpy as np

from app.core.config import settings
from app.core.exceptions import FaissIndexError, FaissIndexMissingError
from app.core.logging import get_logger

logger = get_logger("services.faiss")


class FaissIndexService:
    """Thread-safe wrapper around a single FAISS IndexIDMap(IndexFlatIP)."""

    def __init__(self, dimension: int | None = None, index_path: str | None = None):
        self._dimension = dimension or settings.embedding_dimension
        self._index_path = Path(index_path or settings.faiss_index_path)
        self._index: faiss.IndexIDMap | None = None
        self._lock = threading.RLock()

    # -----------------------------------------------------------------
    # Lifecycle
    # -----------------------------------------------------------------

    def _new_empty_index(self) -> faiss.IndexIDMap:
        """Construct a fresh, empty IndexIDMap(IndexFlatIP) of the configured dimension."""
        base_index = faiss.IndexFlatIP(self._dimension)
        return faiss.IndexIDMap(base_index)

    def load_or_create(self) -> None:
        """
        Load the FAISS index from disk if present, otherwise create an
        empty one in memory. Idempotent — safe to call multiple times
        (e.g. once at app startup).
        """
        with self._lock:
            if self._index is not None:
                return

            if self._index_path.exists():
                try:
                    self._index = faiss.read_index(str(self._index_path))
                    logger.info(
                        "faiss_index_loaded",
                        path=str(self._index_path),
                        total_vectors=self._index.ntotal,
                    )
                except Exception as exc:
                    logger.error("faiss_index_load_failed", error=str(exc))
                    raise FaissIndexError(f"Failed to load FAISS index from disk: {exc}") from exc
            else:
                logger.warning("faiss_index_not_found_creating_empty", path=str(self._index_path))
                self._index = self._new_empty_index()

    def is_loaded(self) -> bool:
        return self._index is not None

    def _require_index(self) -> faiss.IndexIDMap:
        if self._index is None:
            raise FaissIndexMissingError()
        return self._index

    def save(self) -> None:
        """Persist the current in-memory index to disk."""
        with self._lock:
            index = self._require_index()
            self._index_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                faiss.write_index(index, str(self._index_path))
                logger.info("faiss_index_saved", path=str(self._index_path), total_vectors=index.ntotal)
            except Exception as exc:
                logger.error("faiss_index_save_failed", error=str(exc))
                raise FaissIndexError(f"Failed to save FAISS index to disk: {exc}") from exc

    # -----------------------------------------------------------------
    # Mutation
    # -----------------------------------------------------------------

    def add(self, faiss_id: int, embedding: np.ndarray) -> None:
        """Add a single vector under a specific, caller-assigned FAISS ID."""
        self.add_batch(np.array([faiss_id], dtype=np.int64), embedding.reshape(1, -1))

    def add_batch(self, faiss_ids: np.ndarray, embeddings: np.ndarray) -> None:
        """
        Add multiple vectors at once (used by bulk upload, per the plan's
        rule to update FAISS once after a batch completes rather than
        one-by-one).
        """
        with self._lock:
            index = self._require_index()
            embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
            faiss_ids = np.ascontiguousarray(faiss_ids, dtype=np.int64)

            if embeddings.shape[0] != faiss_ids.shape[0]:
                raise FaissIndexError(
                    f"Mismatched batch sizes: {faiss_ids.shape[0]} ids vs {embeddings.shape[0]} embeddings"
                )
            if embeddings.shape[1] != self._dimension:
                raise FaissIndexError(
                    f"Embedding dimension {embeddings.shape[1]} does not match "
                    f"index dimension {self._dimension}"
                )

            try:
                index.add_with_ids(embeddings, faiss_ids)
            except Exception as exc:
                logger.error("faiss_add_failed", error=str(exc), count=len(faiss_ids))
                raise FaissIndexError(f"Failed to add vectors to FAISS index: {exc}") from exc

    def remove(self, faiss_id: int) -> None:
        """Remove a single vector by its FAISS ID."""
        self.remove_batch(np.array([faiss_id], dtype=np.int64))

    def remove_batch(self, faiss_ids: np.ndarray) -> int:
        """
        Remove multiple vectors by FAISS ID.

        Returns the number of vectors actually removed (FAISS silently
        ignores IDs that don't exist, so this count can be less than
        len(faiss_ids) — useful for detecting drift against Postgres).
        """
        with self._lock:
            index = self._require_index()
            faiss_ids = np.ascontiguousarray(faiss_ids, dtype=np.int64)
            try:
                selector = faiss.IDSelectorBatch(faiss_ids)
                n_removed = index.remove_ids(selector)
                logger.info("faiss_vectors_removed", requested=len(faiss_ids), removed=n_removed)
                return n_removed
            except Exception as exc:
                logger.error("faiss_remove_failed", error=str(exc))
                raise FaissIndexError(f"Failed to remove vectors from FAISS index: {exc}") from exc

    def reset(self) -> None:
        """Discard all vectors and start with a fresh empty index (used by /faiss/rebuild)."""
        with self._lock:
            self._index = self._new_empty_index()
            logger.info("faiss_index_reset")

    # -----------------------------------------------------------------
    # Search
    # -----------------------------------------------------------------

    def search(self, query_embedding: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Search for the top_k nearest neighbors of a query embedding.

        Returns:
            (scores, faiss_ids) — both shape (top_k,). scores are inner
            products (== cosine similarity, since vectors are
            L2-normalized). faiss_ids of -1 indicate "no result" (e.g.
            index has fewer than top_k vectors total).
        """
        with self._lock:
            index = self._require_index()
            if index.ntotal == 0:
                return np.array([], dtype=np.float32), np.array([], dtype=np.int64)

            query = np.ascontiguousarray(query_embedding, dtype=np.float32).reshape(1, -1)
            if query.shape[1] != self._dimension:
                raise FaissIndexError(
                    f"Query embedding dimension {query.shape[1]} does not match "
                    f"index dimension {self._dimension}"
                )

            k = min(top_k, index.ntotal)
            try:
                scores, ids = index.search(query, k)
            except Exception as exc:
                logger.error("faiss_search_failed", error=str(exc))
                raise FaissIndexError(f"FAISS search failed: {exc}") from exc

            return scores[0], ids[0]

    @property
    def total_vectors(self) -> int:
        """Total number of vectors currently in the index (0 if not loaded)."""
        if self._index is None:
            return 0
        return self._index.ntotal

    @property
    def dimension(self) -> int:
        return self._dimension


# ---------------------------------------------------------------------------
# Process-wide singleton
# ---------------------------------------------------------------------------

_service_instance: FaissIndexService | None = None
_instance_lock = threading.Lock()


def get_faiss_service() -> FaissIndexService:
    """Return the process-wide FaissIndexService singleton."""
    global _service_instance
    if _service_instance is None:
        with _instance_lock:
            if _service_instance is None:
                _service_instance = FaissIndexService()
                _service_instance.load_or_create()
    return _service_instance
