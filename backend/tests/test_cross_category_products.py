"""Cross-category integration tests for the generalized product pipeline."""
import uuid

from tests.helpers import make_image_bytes, product_form


def _create_product(client, *, sku, name, category, subcategory, brand, attributes, color):
    image_bytes = make_image_bytes(color)
    response = client.post(
        "/api/v1/products",
        data=product_form(
            sku,
            name,
            category=category,
            subcategory=subcategory,
            brand=brand,
            attributes=attributes,
            description=f"{name} description",
        ),
        files={"image": (f"{sku}.jpg", image_bytes, "image/jpeg")},
    )
    assert response.status_code == 201, response.text
    return response.json(), image_bytes


def test_cross_category_crud_attributes_and_images(client):
    saree, _ = _create_product(
        client,
        sku="CL-100",
        name="Red Silk Saree",
        category="clothing",
        subcategory="saree",
        brand="Weaver Co",
        attributes='{"color": "red", "material": "silk"}',
        color=(190, 20, 30),
    )
    phone, phone_bytes = _create_product(
        client,
        sku="EL-200",
        name="Black Smartphone",
        category="electronics",
        subcategory="smartphone",
        brand="Acme",
        attributes='{"color": "black", "storage": "128gb"}',
        color=(18, 18, 18),
    )
    shoes, _ = _create_product(
        client,
        sku="FW-300",
        name="Blue Running Shoes",
        category="footwear",
        subcategory="running",
        brand="Stride",
        attributes='{"color": "blue", "size": "9"}',
        color=(20, 60, 190),
    )
    chair, _ = _create_product(
        client,
        sku="FN-400",
        name="Wooden Chair",
        category="furniture",
        subcategory="chair",
        brand="Oakworks",
        attributes='{"color": "brown", "material": "wood"}',
        color=(120, 80, 35),
    )

    # Universal fields, flexible attributes and images are all persisted.
    assert saree["category"] == "clothing"
    assert saree["subcategory"] == "saree"
    assert saree["attributes"] == {"color": "red", "material": "silk"}
    assert len(saree["images"]) == 1
    assert saree["images"][0]["is_primary"] is True
    assert saree["embedding_dimension"] == 768
    assert phone["attributes"]["storage"] == "128gb"
    assert shoes["attributes"]["size"] == "9"
    assert chair["attributes"]["material"] == "wood"
    assert len({saree["id"], phone["id"], shoes["id"], chair["id"]}) == 4

    listing = client.get("/api/v1/products?page=1&page_size=10")
    assert listing.status_code == 200
    assert listing.json()["total"] == 4
    assert len(listing.json()["items"]) == 4

    fetched = client.get(f"/api/v1/products/{phone['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["sku"] == "EL-200"

    # Duplicate SKUs are rejected.
    duplicate = client.post(
        "/api/v1/products",
        data=product_form("EL-200", "Duplicate Phone", category="electronics"),
        files={"image": ("dup.jpg", phone_bytes, "image/jpeg")},
    )
    assert duplicate.status_code == 409

    # Similarity search works through the shared embedding pipeline.
    search = client.post(
        "/api/v1/recognition/search?top_k=5&similarity_threshold=0.0",
        files={"image": ("query.jpg", phone_bytes, "image/jpeg")},
    )
    assert search.status_code == 200, search.text
    payload = search.json()
    assert payload["query_processed"] is True
    assert payload["matches"][0]["product"]["sku"] == "EL-200"
    assert payload["matches"][0]["similarity_score"] > 0.99
    assert payload["total_matches_found"] >= 1

    # Category filtering is applied after visual retrieval.
    clothing_only = client.post(
        "/api/v1/recognition/search?top_k=10&similarity_threshold=-1&category=clothing",
        files={"image": ("query.jpg", phone_bytes, "image/jpeg")},
    )
    assert clothing_only.status_code == 200
    assert {m["product"]["category"] for m in clothing_only.json()["matches"]} == {"clothing"}

    # Metadata filtering uses the flexible attributes JSON.
    red_only = client.post(
        '/api/v1/recognition/search?top_k=10&similarity_threshold=-1&attributes={"color":"red"}',
        files={"image": ("query.jpg", phone_bytes, "image/jpeg")},
    )
    assert red_only.status_code == 200
    assert [m["product"]["sku"] for m in red_only.json()["matches"]] == ["CL-100"]

    # Identify is honest and threshold-based.
    identify = client.post(
        "/api/v1/recognition/identify?similarity_threshold=0.5",
        files={"image": ("query.jpg", phone_bytes, "image/jpeg")},
    )
    assert identify.status_code == 200
    identified = identify.json()
    assert identified["identified"] is True
    assert identified["method"] == "visual_similarity"
    assert identified["product"]["sku"] == "EL-200"
    assert "not a guarantee" in identified["note"]

    # FAISS and the database stay consistent.
    status = client.get("/api/v1/faiss/status").json()
    assert status["total_products_in_db"] == 4
    assert status["total_images_in_db"] == 4
    assert status["total_vectors"] == 4
    assert status["in_sync"] is True

    # Deleting a product removes its row, image and vector.
    deleted = client.delete(f"/api/v1/products/{chair['id']}")
    assert deleted.status_code == 204
    assert client.get(f"/api/v1/products/{chair['id']}").status_code == 404

    status_after = client.get("/api/v1/faiss/status").json()
    assert status_after["total_products_in_db"] == 3
    assert status_after["total_images_in_db"] == 3
    assert status_after["total_vectors"] == 3
    assert status_after["in_sync"] is True


def test_multiple_images_and_metadata_update(client):
    product, _ = _create_product(
        client,
        sku="CL-500",
        name="Multi Image Product",
        category="clothing",
        subcategory="dress",
        brand=None,
        attributes='{"color": "green"}',
        color=(10, 160, 60),
    )

    added = client.post(
        f"/api/v1/products/{product['id']}/images",
        files={"image": ("second.jpg", make_image_bytes((10, 160, 60), accent=(245, 245, 245)), "image/jpeg")},
    )
    assert added.status_code == 201, added.text

    detail = client.get(f"/api/v1/products/{product['id']}").json()
    assert len(detail["images"]) == 2
    status = client.get("/api/v1/faiss/status").json()
    assert status["total_images_in_db"] == 2
    assert status["total_vectors"] == 2

    second_image_id = added.json()["image_id"]
    removed = client.delete(f"/api/v1/products/{product['id']}/images/{second_image_id}")
    assert removed.status_code == 204
    status = client.get("/api/v1/faiss/status").json()
    assert status["total_images_in_db"] == 1
    assert status["total_vectors"] == 1

    updated = client.patch(
        f"/api/v1/products/{product['id']}",
        json={
            "name": "Renamed Product",
            "category": "furniture",
            "subcategory": "chair",
            "attributes": {"material": "wood", "color": "oak"},
        },
    )
    assert updated.status_code == 200, updated.text
    body = updated.json()
    assert body["name"] == "Renamed Product"
    assert body["category"] == "furniture"
    assert body["attributes"] == {"material": "wood", "color": "oak"}

    all_products = client.get("/api/v1/products?category=furniture").json()
    assert all_products["total"] == 1
    assert all_products["items"][0]["id"] == product["id"]


def test_categories_are_data_driven(client):
    categories = client.get("/api/v1/categories")
    assert categories.status_code == 200
    slugs = {item["slug"] for item in categories.json()["items"]}
    assert {"clothing", "electronics", "footwear", "furniture"} <= slugs

    created = client.post(
        "/api/v1/categories",
        json={
            "slug": "musical_instruments",
            "name": "Musical Instruments",
            "attribute_definitions": [
                {"name": "instrument_type", "type": "string", "required": False}
            ],
        },
    )
    assert created.status_code == 201
    assert created.json()["slug"] == "musical_instruments"

    # A product can use a category that has no special schema/code.
    product = client.post(
        "/api/v1/products",
        data=product_form(
            "MI-600",
            "Acoustic Guitar",
            category="musical_instruments",
            attributes='{"instrument_type": "guitar"}',
        ),
        files={"image": ("guitar.jpg", make_image_bytes((150, 90, 40)), "image/jpeg")},
    )
    assert product.status_code == 201, product.text
    assert product.json()["category"] == "musical_instruments"
    assert product.json()["attributes"]["instrument_type"] == "guitar"
