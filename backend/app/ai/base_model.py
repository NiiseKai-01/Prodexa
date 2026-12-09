"""
Abstract embedding model interface.

Any embedding backbone (DINOv2, CLIP, a future fine-tuned model, etc.)
implements this interface. Services and routes depend on this
abstraction, never on a concrete model class directly — swapping
models later means writing one new class, not touching the API layer.
"""
from abc import ABC, abstractmethod

import numpy as np
from PIL import Image


class BaseEmbeddingModel(ABC):
    """Contract every embedding backbone must satisfy."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identifier stored alongside embeddings, e.g. 'facebook/dinov2-base'."""
        raise NotImplementedError

    @property
    @abstractmethod
    def embedding_dimension(self) -> int:
        """Dimensionality of vectors this model produces, e.g. 768."""
        raise NotImplementedError

    @abstractmethod
    def load(self) -> None:
        """
        Load model weights into memory/device.

        Must be idempotent — calling it multiple times should not
        reload the model or leak memory.
        """
        raise NotImplementedError

    @abstractmethod
    def is_loaded(self) -> bool:
        """Whether the model is currently loaded and ready for inference."""
        raise NotImplementedError

    @abstractmethod
    def generate_embedding(self, image: Image.Image) -> np.ndarray:
        """
        Generate an L2-normalized embedding vector for a single PIL image.

        Returns:
            np.ndarray of shape (embedding_dimension,), dtype float32,
            L2-normalized (so cosine similarity == dot product).
        """
        raise NotImplementedError

    @abstractmethod
    def generate_embeddings_batch(self, images: list[Image.Image]) -> np.ndarray:
        """
        Generate L2-normalized embeddings for a batch of PIL images.

        Returns:
            np.ndarray of shape (len(images), embedding_dimension), dtype float32.
        """
        raise NotImplementedError
