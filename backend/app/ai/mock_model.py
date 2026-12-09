"""
Mock embedding model for testing.

Produces deterministic, L2-normalized pseudo-embeddings from an image's
pixel content (via a simple hash) without loading any real ML weights.
This lets the full API (routes, FAISS indexing, DB writes) be tested
end-to-end quickly, without downloading DINOv2 or needing a GPU/CPU
capable of running it.

Never used in production — wired in only when
settings.app_env == "test" (see app/ai/model_factory.py).
"""
import numpy as np
from PIL import Image

from app.ai.base_model import BaseEmbeddingModel
from app.ai.preprocessing import l2_normalize


class MockEmbeddingModel(BaseEmbeddingModel):
    """Deterministic fake embedding model for tests."""

    def __init__(self, dimension: int = 768):
        self._dimension = dimension
        self._loaded = False

    @property
    def model_name(self) -> str:
        return "mock-embedding-model"

    @property
    def embedding_dimension(self) -> int:
        return self._dimension

    def load(self) -> None:
        self._loaded = True

    def is_loaded(self) -> bool:
        return self._loaded

    def _hash_image_to_vector(self, image: Image.Image) -> np.ndarray:
        small = image.convert("RGB").resize((96, 96))
        raw = np.asarray(small, dtype=np.float32)
        corners = np.concatenate([
            raw[:8, :8].reshape(-1, 3), raw[:8, -8:].reshape(-1, 3),
            raw[-8:, :8].reshape(-1, 3), raw[-8:, -8:].reshape(-1, 3),
        ])
        background = np.median(corners, axis=0)
        mask = np.linalg.norm(raw - background, axis=2) > 22
        if mask.sum() < mask.size * 0.08:
            mask = np.ones_like(mask)
        pixels = (raw[mask] / 255.0).astype(np.float32)
        quantized = np.minimum((pixels * 3).astype(np.int32), 2)
        bins = (quantized[..., 0] * 9 + quantized[..., 1] * 3 + quantized[..., 2]).ravel()
        colors = np.bincount(bins, minlength=27).astype(np.float32)
        colors /= max(colors.sum(), 1.0)

        gray = raw.mean(axis=2) / 255.0
        gx = np.zeros_like(gray)
        gy = np.zeros_like(gray)
        gx[:, 1:] = gray[:, 1:] - gray[:, :-1]
        gy[1:, :] = gray[1:, :] - gray[:-1, :]
        magnitude = (np.hypot(gx, gy) * mask).ravel()
        angle = (np.arctan2(gy, gx) % np.pi).ravel()
        angle_bins = np.minimum((angle / np.pi * 8).astype(np.int32), 7)
        texture = np.bincount(angle_bins, weights=magnitude, minlength=8).astype(np.float32)
        texture /= max(texture.sum(), 1e-6)

        features = np.concatenate([
            colors,
            texture * 0.5,
            pixels.mean(axis=0) * 0.5,
            pixels.std(axis=0) * 0.5,
        ])
        vector = np.zeros(self._dimension, dtype=np.float32)
        vector[: features.size] = features
        return vector

    def generate_embedding(self, image: Image.Image) -> np.ndarray:
        if not self._loaded:
            self.load()
        vector = self._hash_image_to_vector(image)
        return l2_normalize(vector)

    def generate_embeddings_batch(self, images: list[Image.Image]) -> np.ndarray:
        if not images:
            return np.empty((0, self._dimension), dtype=np.float32)
        if not self._loaded:
            self.load()
        vectors = np.stack([self._hash_image_to_vector(img) for img in images])
        return l2_normalize(vectors)
