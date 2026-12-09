"""
Storage backend factory.

Single place that decides which BaseStorageBackend implementation the
rest of the app receives, driven by settings.storage_backend. Routes
and services always call `get_storage_backend()` — never import
LocalStorageBackend directly.
"""
import threading

from app.core.config import settings
from app.core.exceptions import ProdexaAppException
from app.storage.base_storage import BaseStorageBackend

_backend_instance: BaseStorageBackend | None = None
_lock = threading.Lock()


def get_storage_backend() -> BaseStorageBackend:
    """Return the process-wide storage backend singleton."""
    global _backend_instance
    if _backend_instance is not None:
        return _backend_instance

    with _lock:
        if _backend_instance is not None:
            return _backend_instance

        if settings.storage_backend == "local":
            from app.storage.local_storage import LocalStorageBackend

            _backend_instance = LocalStorageBackend()
        else:
            # Placeholder for future backends (s3, r2, minio, ...).
            # Raising here rather than silently falling back to local
            # avoids accidentally writing production images to disk
            # inside an ephemeral container.
            raise ProdexaAppException(
                f"Unsupported STORAGE_BACKEND '{settings.storage_backend}'. "
                "Only 'local' is currently implemented.",
                status_code=500,
            )

        return _backend_instance


def reset_storage_backend_for_testing() -> None:
    """Clear the cached backend instance. Only intended for test teardown."""
    global _backend_instance
    _backend_instance = None
