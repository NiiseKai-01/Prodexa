"""
Custom exception hierarchy for Prodexa.

Using typed exceptions (instead of raising HTTPException deep inside
services) keeps business logic decoupled from FastAPI/HTTP concerns.
Route handlers never need try/except: the global handlers in
``app/api/exception_handlers.py`` translate these into JSON responses.
"""


class ProdexaAppException(Exception):
    """Base exception for all application-specific errors."""

    def __init__(self, message: str, *, status_code: int = 500):
        self.message = message
        self.status_code = status_code
        super().__init__(message)


class InvalidImageError(ProdexaAppException):
    """Raised when an uploaded file is not a valid/allowed image."""

    def __init__(self, message: str = "Invalid or unsupported image file."):
        super().__init__(message, status_code=400)


class ImageTooLargeError(ProdexaAppException):
    """Raised when an uploaded image exceeds the configured size limit."""

    def __init__(self, message: str = "Uploaded image exceeds the maximum allowed size."):
        super().__init__(message, status_code=413)


class CorruptImageError(ProdexaAppException):
    """Raised when an image file cannot be decoded/opened."""

    def __init__(self, message: str = "Uploaded image file is corrupt or unreadable."):
        super().__init__(message, status_code=422)


class MissingImageError(ProdexaAppException):
    """Raised when an expected image file is missing from the request."""

    def __init__(self, message: str = "No image file was provided."):
        super().__init__(message, status_code=400)


class DuplicateSKUError(ProdexaAppException):
    """Raised when attempting to insert a product with an existing SKU."""

    def __init__(self, sku: str):
        super().__init__(
            f"A product with SKU '{sku}' already exists.",
            status_code=409,
        )


class ProductNotFoundError(ProdexaAppException):
    """Raised when a requested product ID does not exist."""

    def __init__(self, product_id: str):
        super().__init__(f"Product with id '{product_id}' was not found.", status_code=404)


class ProductImageNotFoundError(ProdexaAppException):
    """Raised when a requested image does not exist for a product."""

    def __init__(self, image_id: str):
        super().__init__(f"Product image with id '{image_id}' was not found.", status_code=404)


class InvalidAttributeFilterError(ProdexaAppException):
    """Raised when a metadata/attribute filter payload cannot be parsed."""

    def __init__(self, message: str = "Invalid attribute filter."):
        super().__init__(message, status_code=400)


class ModelLoadError(ProdexaAppException):
    """Raised when the embedding model fails to load."""

    def __init__(self, message: str = "Failed to load the embedding model."):
        super().__init__(message, status_code=503)


class ModelInferenceError(ProdexaAppException):
    """Raised when embedding generation fails for a valid image."""

    def __init__(self, message: str = "Failed to generate embedding for the image."):
        super().__init__(message, status_code=500)


class FaissIndexError(ProdexaAppException):
    """Raised for FAISS index read/write/search failures."""

    def __init__(self, message: str = "FAISS index operation failed."):
        super().__init__(message, status_code=500)


class FaissIndexMissingError(FaissIndexError):
    """Raised when the FAISS index file/mapping cannot be found and is required."""

    def __init__(self, message: str = "FAISS index is missing. Run /faiss/rebuild to regenerate it."):
        super().__init__(message)
        self.status_code = 503


class DatabaseOperationError(ProdexaAppException):
    """Raised when a database transaction fails."""

    def __init__(self, message: str = "A database operation failed."):
        super().__init__(message, status_code=500)
