"""
Prodexa FastAPI application entrypoint.

Assembles the full app: routes, CORS, rate limiting, global exception
handlers, static file serving for uploaded images, and startup/shutdown
lifecycle (eager-loads the embedding model and FAISS index once, seeds
optional category metadata, so the first real request isn't slowed down
by lazy loading).
"""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from app.ai.model_factory import get_active_embedding_model
from app.api.exception_handlers import register_exception_handlers
from app.api.routes import categories, faiss_admin, health, products, recognition
from app.core.config import settings
from app.core.logging import configure_logging, get_logger
from app.core.rate_limit import limiter
from app.database.session import SessionLocal
from app.services.category_service import seed_default_categories
from app.services.faiss_service import get_faiss_service
from app.storage.storage_factory import get_storage_backend

configure_logging()
logger = get_logger("app.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup: ensure storage exists, eagerly load the embedding model and
    FAISS index, and seed optional category metadata.

    Shutdown: nothing to clean up (DB connections are per-request; the
    FAISS index is persisted on every write, not only at shutdown).
    """
    logger.info("app_startup_begin", app_env=settings.app_env)

    get_storage_backend()

    model = get_active_embedding_model()
    model.load()
    logger.info(
        "embedding_model_ready",
        model_name=model.model_name,
        dimension=model.embedding_dimension,
    )

    faiss_service = get_faiss_service()
    faiss_service.load_or_create()
    logger.info("faiss_index_ready", total_vectors=faiss_service.total_vectors)

    # Category metadata is optional and must never prevent the API from
    # starting (e.g. a fresh database before migrations have run).
    try:
        with SessionLocal() as db:
            seed_default_categories(db)
    except Exception as exc:  # pragma: no cover - defensive startup guard
        logger.warning("category_seed_skipped", error=str(exc))

    logger.info("app_startup_complete")
    yield
    logger.info("app_shutdown")


def create_app() -> FastAPI:
    """Application factory — keeps app construction testable."""
    app = FastAPI(
        title=settings.app_name,
        description=(
            "Multi-product visual recognition and similarity retrieval API. "
            "Index arbitrary product categories and search by image using "
            "deep-learning embeddings and FAISS vector similarity."
        ),
        version="2.0.0",
        lifespan=lifespan,
    )

    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(app)

    app.include_router(health.router, prefix=settings.api_v1_prefix)
    app.include_router(products.router, prefix=settings.api_v1_prefix)
    app.include_router(recognition.router, prefix=settings.api_v1_prefix)
    app.include_router(categories.router, prefix=settings.api_v1_prefix)
    app.include_router(faiss_admin.router, prefix=settings.api_v1_prefix)

    # StaticFiles validates the directory at mount/import time, before the
    # lifespan startup hook runs, so create it explicitly first.
    Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
    app.mount("/images", StaticFiles(directory=settings.upload_dir), name="images")

    return app


app = create_app()
