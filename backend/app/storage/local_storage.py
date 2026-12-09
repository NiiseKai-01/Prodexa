"""
Local filesystem storage backend.

Stores uploaded product images under settings.upload_dir. Filenames are
made collision-safe via a UUID prefix, and all paths are validated to
stay within the upload directory (defense against path traversal from
a malicious or malformed original filename).
"""
import uuid
from pathlib import Path

from app.core.config import settings
from app.core.exceptions import ProdexaAppException
from app.core.logging import get_logger
from app.storage.base_storage import BaseStorageBackend

logger = get_logger("storage.local")


class LocalStorageError(ProdexaAppException):
    """Raised for local filesystem storage failures."""

    def __init__(self, message: str = "Local storage operation failed."):
        super().__init__(message, status_code=500)


class LocalStorageBackend(BaseStorageBackend):
    """Filesystem-backed storage, rooted at settings.upload_dir."""

    def __init__(self, base_dir: str | None = None):
        self._base_dir = Path(base_dir or settings.upload_dir).resolve()
        self._base_dir.mkdir(parents=True, exist_ok=True)

    def _sanitize_filename(self, filename: str) -> str:
        """
        Strip directory components and unsafe characters from a
        user-supplied filename, keeping only the extension worth
        preserving (for content-type inference / human readability).
        """
        name = Path(filename).name  # drops any '../' or directory parts
        suffix = Path(name).suffix.lower()
        allowed_suffixes = {".jpg", ".jpeg", ".png", ".webp"}
        if suffix not in allowed_suffixes:
            suffix = ".jpg"  # safe fallback; actual bytes are validated separately by preprocessing
        return f"{uuid.uuid4().hex}{suffix}"

    def _resolve_safe_path(self, path: str) -> Path:
        """
        Resolve a stored path/key to an absolute filesystem path, and
        verify it's still contained within base_dir. Prevents path
        traversal if a `path` value were ever manipulated.
        """
        candidate = (self._base_dir / path).resolve()
        if self._base_dir not in candidate.parents and candidate != self._base_dir:
            raise LocalStorageError(f"Resolved path escapes storage root: {path}")
        return candidate

    def save(self, file_bytes: bytes, filename: str) -> str:
        safe_name = self._sanitize_filename(filename)
        target_path = self._base_dir / safe_name
        try:
            target_path.write_bytes(file_bytes)
        except OSError as exc:
            logger.error("local_storage_save_failed", filename=filename, error=str(exc))
            raise LocalStorageError(f"Failed to save file '{filename}': {exc}") from exc

        logger.info("local_storage_saved", path=safe_name, size_bytes=len(file_bytes))
        # Return a relative key (not an absolute host path) so it's portable
        # across environments/containers and safe to store in the DB.
        return safe_name

    def read(self, path: str) -> bytes:
        full_path = self._resolve_safe_path(path)
        if not full_path.exists():
            raise LocalStorageError(f"File not found: {path}")
        try:
            return full_path.read_bytes()
        except OSError as exc:
            logger.error("local_storage_read_failed", path=path, error=str(exc))
            raise LocalStorageError(f"Failed to read file '{path}': {exc}") from exc

    def delete(self, path: str) -> bool:
        full_path = self._resolve_safe_path(path)
        if not full_path.exists():
            return False
        try:
            full_path.unlink()
            logger.info("local_storage_deleted", path=path)
            return True
        except OSError as exc:
            logger.error("local_storage_delete_failed", path=path, error=str(exc))
            raise LocalStorageError(f"Failed to delete file '{path}': {exc}") from exc

    def exists(self, path: str) -> bool:
        try:
            full_path = self._resolve_safe_path(path)
        except LocalStorageError:
            return False
        return full_path.exists()

    def get_url(self, path: str) -> str:
        # Served via a static file mount at /images/<path> — see app/main.py
        return f"/images/{path}"
