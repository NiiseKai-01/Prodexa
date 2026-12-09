"""
Embedding model factory.

Single place that decides which BaseEmbeddingModel implementation the
rest of the app receives. Routes/services always call
`get_active_embedding_model()` — never import DinoV2EmbeddingModel or
MockEmbeddingModel directly — so testing and swapping backbones never
requires touching business logic.
"""
import threading

from app.ai.base_model import BaseEmbeddingModel
from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger("ai.model_factory")

_active_model: BaseEmbeddingModel | None = None
_factory_lock = threading.Lock()


def get_active_embedding_model() -> BaseEmbeddingModel:
    """
    Return the process-wide embedding model appropriate for the current
    environment.

    - settings.app_env == "test"  -> MockEmbeddingModel (fast, deterministic, no weights)
    - otherwise                   -> DinoV2EmbeddingModel singleton (real inference)
    """
    global _active_model
    if _active_model is not None:
        return _active_model

    with _factory_lock:
        if _active_model is not None:
            return _active_model

        if settings.app_env == "test":
            from app.ai.mock_model import MockEmbeddingModel

            logger.info("using_mock_embedding_model", reason="app_env=test")
            _active_model = MockEmbeddingModel(dimension=settings.embedding_dimension)
        else:
            from app.ai.dinov2_model import get_embedding_model

            _active_model = get_embedding_model()

        return _active_model


def reset_active_model_for_testing() -> None:
    """Clear the cached model instance. Only intended for use in test teardown."""
    global _active_model
    _active_model = None
