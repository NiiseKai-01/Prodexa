"""
Image preprocessing utilities.

Kept separate from the model wrapper so preprocessing logic can be
unit-tested independently of any ML framework, and reused by both
single-image and batch code paths.
"""
import io

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.core.exceptions import CorruptImageError


def load_image_from_bytes(image_bytes: bytes) -> Image.Image:
    """
    Decode raw image bytes into a PIL Image, normalized to RGB.

    Handles EXIF orientation (common with phone camera uploads) and
    converts any input mode (grayscale, RGBA, palette, CMYK) to RGB,
    since the embedding model expects consistent 3-channel input.

    Raises:
        CorruptImageError: if the bytes cannot be decoded as an image.
    """
    try:
        image = Image.open(io.BytesIO(image_bytes))
        image = ImageOps.exif_transpose(image)  # correct phone-camera rotation
        if image.mode != "RGB":
            image = image.convert("RGB")
        # Force-load pixel data now so truncated/corrupt files fail here,
        # not later during model inference.
        image.load()
        return image
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise CorruptImageError(f"Could not decode image: {exc}") from exc


def resize_with_padding(image: Image.Image, target_size: int) -> Image.Image:
    """
    Resize an image to a square (target_size x target_size) while
    preserving aspect ratio, padding with white to fill the remainder.

    Product photos are often non-square (garment shots, folded fabric,
    objects photographed at an angle, etc.); naive resizing would distort
    patterns and colours that the embedding model relies on for similarity
    matching. Padding preserves the true aspect ratio of the visual content.
    """
    image = image.copy()
    image.thumbnail((target_size, target_size), Image.LANCZOS)

    padded = Image.new("RGB", (target_size, target_size), (255, 255, 255))
    offset_x = (target_size - image.width) // 2
    offset_y = (target_size - image.height) // 2
    padded.paste(image, (offset_x, offset_y))
    return padded


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    """
    L2-normalize a vector (or batch of vectors along the last axis).

    Normalizing means cosine similarity between two vectors reduces to
    a plain dot product, which is what FAISS's IndexFlatIP computes —
    this is what makes inner-product search equivalent to cosine
    similarity search.
    """
    vector = np.asarray(vector, dtype=np.float32)
    if vector.ndim == 1:
        norm = np.linalg.norm(vector)
        if norm == 0:
            return vector
        return vector / norm

    norms = np.linalg.norm(vector, axis=-1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)  # avoid divide-by-zero for degenerate rows
    return vector / norms


def validate_image_dimensions(
    image: Image.Image, min_dimension: int = 32, max_dimension: int = 8000
) -> None:
    """
    Sanity-check image dimensions before spending compute on inference.

    Rejects images too small to carry meaningful pattern detail, and
    absurdly large images that could be a memory-exhaustion vector.
    """
    width, height = image.size
    if width < min_dimension or height < min_dimension:
        raise CorruptImageError(
            f"Image dimensions ({width}x{height}) are too small; "
            f"minimum is {min_dimension}x{min_dimension}."
        )
    if width > max_dimension or height > max_dimension:
        raise CorruptImageError(
            f"Image dimensions ({width}x{height}) are too large; "
            f"maximum is {max_dimension}x{max_dimension}."
        )
