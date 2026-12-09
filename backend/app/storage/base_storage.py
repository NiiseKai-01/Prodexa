"""
Abstract storage backend interface.

Mirrors the pattern used for embedding models (app/ai/base_model.py):
services and routes depend on this interface, never on a concrete
backend directly. Swapping local disk for S3/R2/MinIO later means
writing one new class, not touching upload/delete call sites.
"""
from abc import ABC, abstractmethod


class BaseStorageBackend(ABC):
    """Contract every storage backend must satisfy."""

    @abstractmethod
    def save(self, file_bytes: bytes, filename: str) -> str:
        """
        Persist file bytes under a (possibly de-duplicated/sanitized)
        filename and return the storage path/key to save in the
        database's `image_path` column.
        """
        raise NotImplementedError

    @abstractmethod
    def read(self, path: str) -> bytes:
        """Read back the raw bytes for a previously saved path/key."""
        raise NotImplementedError

    @abstractmethod
    def delete(self, path: str) -> bool:
        """
        Delete a previously saved file. Returns True if a file was
        deleted, False if it didn't exist (not an error — deletion is
        idempotent).
        """
        raise NotImplementedError

    @abstractmethod
    def exists(self, path: str) -> bool:
        """Whether a file exists at the given path/key."""
        raise NotImplementedError

    @abstractmethod
    def get_url(self, path: str) -> str:
        """
        Return a URL/reference the client can use to fetch the image
        (e.g. a local static-mount path, or a signed S3 URL).
        """
        raise NotImplementedError
