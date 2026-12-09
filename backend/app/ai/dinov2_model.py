"""
DINOv2 embedding model wrapper.

Implements BaseEmbeddingModel using Meta's DINOv2 (via HuggingFace
transformers). DINOv2 is a self-supervised vision transformer that
produces strong general-purpose visual features — well suited to
cross-category pattern/texture matching without needing a category-specific
fine-tune.

Model loading is expensive (weights download + device placement), so
this module exposes a process-wide singleton via `get_embedding_model()`
rather than instantiating a new model per request.
"""
import threading

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from app.ai.base_model import BaseEmbeddingModel
from app.ai.preprocessing import l2_normalize
from app.core.config import settings
from app.core.exceptions import ModelInferenceError, ModelLoadError
from app.core.logging import get_logger

logger = get_logger("ai.dinov2")


class DinoV2EmbeddingModel(BaseEmbeddingModel):
    """DINOv2-based embedding model. See BaseEmbeddingModel for the contract."""

    def __init__(self, model_name: str | None = None, device: str | None = None):
        self._model_name = model_name or settings.model_name
        self._device = device or settings.device
        self._model: AutoModel | None = None
        self._processor: AutoImageProcessor | None = None
        self._embedding_dimension = settings.embedding_dimension
        self._load_lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def embedding_dimension(self) -> int:
        return self._embedding_dimension

    def is_loaded(self) -> bool:
        return self._model is not None and self._processor is not None

    def load(self) -> None:
        """
        Load DINOv2 weights and processor. Idempotent and thread-safe:
        concurrent callers (e.g. FastAPI startup + first request racing)
        will block on the lock rather than double-loading the model.
        """
        if self.is_loaded():
            return

        with self._load_lock:
            # Re-check inside the lock in case another thread just finished loading.
            if self.is_loaded():
                return

            logger.info("loading_embedding_model", model_name=self._model_name, device=self._device)
            try:
                self._processor = AutoImageProcessor.from_pretrained(self._model_name)
                self._model = AutoModel.from_pretrained(self._model_name)
                self._model.to(self._device)
                self._model.eval()

                # Verify the configured embedding dimension actually matches the
                # model's real output dimension — catches config/model mismatches
                # (e.g. .env says 768 but someone points MODEL_NAME at dinov2-large)
                # before it silently produces wrongly-shaped vectors at inference time.
                actual_dim = getattr(self._model.config, "hidden_size", None)
                if actual_dim is not None and actual_dim != self._embedding_dimension:
                    logger.warning(
                        "embedding_dimension_mismatch",
                        configured=self._embedding_dimension,
                        actual=actual_dim,
                    )
                    self._embedding_dimension = actual_dim

            except Exception as exc:
                self._model = None
                self._processor = None
                logger.error("model_load_failed", error=str(exc))
                raise ModelLoadError(f"Failed to load model '{self._model_name}': {exc}") from exc

            logger.info("embedding_model_loaded", model_name=self._model_name, dimension=self._embedding_dimension)

    def _ensure_loaded(self) -> None:
        if not self.is_loaded():
            self.load()

    @torch.inference_mode()
    def generate_embedding(self, image: Image.Image) -> np.ndarray:
        """Generate a single L2-normalized embedding. See BaseEmbeddingModel."""
        self._ensure_loaded()
        try:
            inputs = self._processor(images=image, return_tensors="pt").to(self._device)
            outputs = self._model(**inputs)
            # Use the [CLS] token / pooled output as the global image representation.
            # DINOv2's pooler_output is the standard choice for whole-image embeddings
            # (as opposed to patch tokens, which are for dense/local tasks).
            embedding = outputs.pooler_output.squeeze(0).cpu().numpy().astype(np.float32)
            return l2_normalize(embedding)
        except Exception as exc:
            logger.error("embedding_generation_failed", error=str(exc))
            raise ModelInferenceError(f"Failed to generate embedding: {exc}") from exc

    @torch.inference_mode()
    def generate_embeddings_batch(self, images: list[Image.Image]) -> np.ndarray:
        """Generate L2-normalized embeddings for a batch of images. See BaseEmbeddingModel."""
        if not images:
            return np.empty((0, self._embedding_dimension), dtype=np.float32)

        self._ensure_loaded()
        try:
            inputs = self._processor(images=images, return_tensors="pt").to(self._device)
            outputs = self._model(**inputs)
            embeddings = outputs.pooler_output.cpu().numpy().astype(np.float32)
            return l2_normalize(embeddings)
        except Exception as exc:
            logger.error("batch_embedding_generation_failed", error=str(exc), batch_size=len(images))
            raise ModelInferenceError(f"Failed to generate batch embeddings: {exc}") from exc


# ---------------------------------------------------------------------------
# Process-wide singleton
# ---------------------------------------------------------------------------

_model_instance: DinoV2EmbeddingModel | None = None
_instance_lock = threading.Lock()


def get_embedding_model() -> DinoV2EmbeddingModel:
    """
    Return the process-wide singleton DINOv2 model instance.

    Thread-safe double-checked locking ensures only one instance is
    ever constructed, even if multiple requests arrive before the
    first model load completes.
    """
    global _model_instance
    if _model_instance is None:
        with _instance_lock:
            if _model_instance is None:
                _model_instance = DinoV2EmbeddingModel()
    return _model_instance
