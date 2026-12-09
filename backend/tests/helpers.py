"""Shared test helpers."""
import io

from PIL import Image, ImageDraw


def make_image_bytes(color=(200, 30, 40), size=(128, 128), *, accent=None) -> bytes:
    """Generate a small deterministic JPEG for API tests."""
    image = Image.new("RGB", size, color)
    draw = ImageDraw.Draw(image)
    accent = accent or tuple(max(0, min(255, 255 - c)) for c in color)
    # A few contrasting shapes give the demo embedding texture as well as colour.
    draw.rectangle([size[0] // 4, size[1] // 4, size[0] * 3 // 4, size[1] * 3 // 4], fill=accent)
    for offset in range(0, size[0], 16):
        draw.line([(offset, 0), (0, offset)], fill=accent, width=2)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    return buffer.getvalue()


def product_form(
    sku: str,
    name: str,
    *,
    category: str,
    subcategory: str | None = None,
    brand: str | None = None,
    attributes: str = "{}",
    description: str | None = None,
) -> dict:
    """Build multipart form fields for a product create request."""
    data = {
        "sku": sku,
        "name": name,
        "category": category,
        "attributes": attributes,
    }
    if subcategory is not None:
        data["subcategory"] = subcategory
    if brand is not None:
        data["brand"] = brand
    if description is not None:
        data["description"] = description
    return data
