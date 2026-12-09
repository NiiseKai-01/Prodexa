"""
Upload validation helpers shared across routes that accept image files.
"""
from fastapi import UploadFile

from app.core.config import settings
from app.core.exceptions import ImageTooLargeError, InvalidImageError, MissingImageError


async def read_and_validate_upload(file: UploadFile | None) -> bytes:
    """
    Validate an UploadFile's presence, content-type, and size, then
    return its raw bytes.

    Raises:
        MissingImageError: if file is None.
        InvalidImageError: if content_type is not in the allowed list.
        ImageTooLargeError: if the file exceeds max_upload_size_bytes.
    """
    if file is None or file.filename is None or file.filename == "":
        raise MissingImageError()

    if file.content_type not in settings.allowed_image_types_list:
        raise InvalidImageError(
            f"Unsupported content type '{file.content_type}'. "
            f"Allowed types: {', '.join(settings.allowed_image_types_list)}"
        )

    file_bytes = await file.read()

    if len(file_bytes) == 0:
        raise MissingImageError("Uploaded file is empty.")

    if len(file_bytes) > settings.max_upload_size_bytes:
        raise ImageTooLargeError(
            f"File size ({len(file_bytes) / 1024 / 1024:.2f}MB) exceeds "
            f"the {settings.max_upload_size_mb}MB limit."
        )

    return file_bytes
