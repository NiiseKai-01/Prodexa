"""
Regression test for the bundled crop-based demo.

The mock/demo embedding is deliberately crop-tolerant: a fabric or collar
crop of a product should retrieve its parent product as the top match.
This guards the migration against regressions in the demo embedding and
the recognition pipeline.
"""
import json
from pathlib import Path

from tests.helpers import product_form

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def test_bundled_crops_still_match_their_parent_products(client):
    manifest = json.loads((DATA_DIR / "manifest.json").read_text())
    products = manifest["products"]

    created_skus = []
    for product in products:
        image_bytes = (DATA_DIR / product["image"]).read_bytes()
        response = client.post(
            "/api/v1/products",
            data=product_form(
                product["sku"],
                product["name"],
                category=product["category"],
                subcategory=product["subcategory"],
                attributes=json.dumps(product["attributes"]),
                description=product["description"],
            ),
            files={"image": (f"{product['sku']}.jpg", image_bytes, "image/jpeg")},
        )
        assert response.status_code == 201, response.text
        created_skus.append(product["sku"])

    assert len(created_skus) == 12

    status = client.get("/api/v1/faiss/status").json()
    assert status["total_products_in_db"] == 12
    assert status["total_images_in_db"] == 12
    assert status["in_sync"] is True

    total_crops = 0
    correct_top_matches = 0

    for product in products:
        for crop_path in product["crops"]:
            total_crops += 1
            crop_bytes = (DATA_DIR / crop_path).read_bytes()
            response = client.post(
                "/api/v1/recognition/search?top_k=12&similarity_threshold=-1",
                files={"image": (crop_path.split("/")[-1], crop_bytes, "image/jpeg")},
            )
            assert response.status_code == 200, response.text
            matches = response.json()["matches"]
            assert matches, f"No matches returned for {crop_path}"
            if matches[0]["product"]["sku"] == product["sku"]:
                correct_top_matches += 1

    assert total_crops == 36
    # The pre-migration demo achieved 29/36 top-1 matches. Keep that floor.
    assert correct_top_matches >= 29, (
        f"Crop regression: only {correct_top_matches}/{total_crops} crops "
        "returned their parent product as the top match."
    )
