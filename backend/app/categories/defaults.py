"""
Default category metadata for the Prodexa demo.

These are *examples*, not a closed enumeration. Products may use any
category string; this registry simply provides display names, optional
hierarchy and optional attribute definitions for clients. Adding a new
category is a data/config change — never a recognition-engine change.

The attribute definitions are advisory: they document likely fields but
do not make category-specific attributes mandatory in the universal
product schema.
"""

DEFAULT_CATEGORIES: list[dict] = [
    {
        "slug": "clothing",
        "name": "Clothing & Apparel",
        "parent_slug": None,
        "description": "Garments and wearable textiles, including sarees, shirts, dresses and kurtas.",
        "attribute_definitions": [
            {"name": "color", "type": "string", "required": False},
            {"name": "material", "type": "string", "required": False},
            {"name": "pattern", "type": "string", "required": False},
            {"name": "size", "type": "string", "required": False},
            {"name": "gender", "type": "string", "required": False},
        ],
    },
    {
        "slug": "footwear",
        "name": "Footwear",
        "parent_slug": None,
        "description": "Shoes, sandals, boots and other footwear.",
        "attribute_definitions": [
            {"name": "color", "type": "string", "required": False},
            {"name": "material", "type": "string", "required": False},
            {"name": "size", "type": "string", "required": False},
            {"name": "style", "type": "string", "required": False},
        ],
    },
    {
        "slug": "electronics",
        "name": "Electronics",
        "parent_slug": None,
        "description": "Phones, laptops, audio and other consumer electronics.",
        "attribute_definitions": [
            {"name": "color", "type": "string", "required": False},
            {"name": "storage", "type": "string", "required": False},
            {"name": "connectivity", "type": "string", "required": False},
            {"name": "screen_size", "type": "string", "required": False},
        ],
    },
    {
        "slug": "furniture",
        "name": "Furniture",
        "parent_slug": None,
        "description": "Chairs, tables, storage and other home furniture.",
        "attribute_definitions": [
            {"name": "material", "type": "string", "required": False},
            {"name": "color", "type": "string", "required": False},
            {"name": "dimensions", "type": "string", "required": False},
            {"name": "style", "type": "string", "required": False},
        ],
    },
    {
        "slug": "accessories",
        "name": "Accessories",
        "parent_slug": None,
        "description": "Bags, jewellery, watches and other personal accessories.",
        "attribute_definitions": [
            {"name": "color", "type": "string", "required": False},
            {"name": "material", "type": "string", "required": False},
            {"name": "style", "type": "string", "required": False},
        ],
    },
    {
        "slug": "home_decor",
        "name": "Home Decor",
        "parent_slug": None,
        "description": "Decorative objects, textiles and furnishings for the home.",
        "attribute_definitions": [
            {"name": "color", "type": "string", "required": False},
            {"name": "material", "type": "string", "required": False},
            {"name": "theme", "type": "string", "required": False},
        ],
    },
    {
        "slug": "beauty",
        "name": "Beauty & Personal Care",
        "parent_slug": None,
        "description": "Cosmetics, skincare and personal-care products.",
        "attribute_definitions": [
            {"name": "color", "type": "string", "required": False},
            {"name": "volume", "type": "string", "required": False},
            {"name": "skin_type", "type": "string", "required": False},
        ],
    },
    {
        "slug": "sports",
        "name": "Sports & Outdoors",
        "parent_slug": None,
        "description": "Sports equipment, fitness gear and outdoor products.",
        "attribute_definitions": [
            {"name": "color", "type": "string", "required": False},
            {"name": "material", "type": "string", "required": False},
            {"name": "sport", "type": "string", "required": False},
        ],
    },
    {
        "slug": "uncategorized",
        "name": "Uncategorized",
        "parent_slug": None,
        "description": "Products whose category has not been specified.",
        "attribute_definitions": [],
    },
]
