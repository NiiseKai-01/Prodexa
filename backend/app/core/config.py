"""
Centralized application configuration.

All configuration is environment-driven via ``.env``. No paths, secrets,
or model names should be hardcoded elsewhere in the codebase — import
``settings`` from this module instead.
"""
from functools import lru_cache
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application-wide settings, populated from environment variables / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- App ---
    app_name: str = "Prodexa API"
    app_env: str = "development"
    debug: bool = True
    api_v1_prefix: str = "/api/v1"

    # --- Database ---
    database_url: str = (
        "postgresql+psycopg2://prodexa_user:prodexa_pass@localhost:5432/prodexa_db"
    )

    # --- Storage ---
    storage_backend: str = "local"
    upload_dir: str = "uploaded_images"
    max_upload_size_mb: int = 10
    allowed_image_types: str = "image/jpeg,image/png,image/webp"

    # Future object storage
    s3_bucket_name: str = ""
    s3_access_key: str = ""
    s3_secret_key: str = ""
    s3_endpoint_url: str = ""
    s3_region: str = ""

    # --- AI model ---
    model_name: str = "facebook/dinov2-base"
    embedding_dimension: int = 768
    device: str = "cpu"

    # --- FAISS ---
    faiss_index_path: str = "embeddings/faiss.index"
    faiss_mapping_path: str = "embeddings/faiss_mapping.json"
    faiss_index_type: str = "IndexFlatIP"

    # --- Search defaults ---
    default_top_k: int = 5
    default_similarity_threshold: float = 0.75
    # Fetch this many candidates per requested result before deduplicating
    # multiple images of the same product / applying filters.
    recognition_candidate_multiplier: int = 5

    # --- Category metadata ---
    seed_default_categories: bool = True

    # --- Security ---
    cors_origins: str = "*"
    rate_limit_per_minute: int = 60
    secret_key: str = "change-me-in-production"

    # --- Redis / Celery (optional; not used by the request path) ---
    redis_url: str = "redis://localhost:6379/0"

    @property
    def allowed_image_types_list(self) -> List[str]:
        """Parsed list of allowed MIME types."""
        return [t.strip() for t in self.allowed_image_types.split(",") if t.strip()]

    @property
    def cors_origins_list(self) -> List[str]:
        """Parsed list of allowed CORS origins."""
        if self.cors_origins.strip() == "*":
            return ["*"]
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def max_upload_size_bytes(self) -> int:
        """Max upload size converted to bytes."""
        return self.max_upload_size_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    """
    Return a cached Settings instance.

    Using lru_cache ensures the .env file is parsed once and the same
    Settings object is reused across the app (cheap dependency injection
    target for FastAPI's ``Depends``).
    """
    return Settings()


settings = get_settings()
