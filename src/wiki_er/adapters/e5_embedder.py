"""Concrete local embedding adapter backed by `intfloat/multilingual-e5-small`."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

DEFAULT_E5_MODEL_NAME = "intfloat/multilingual-e5-small"
DEFAULT_E5_DIM = 384


class E5LocalEmbedder:
    """Local CPU/GPU embedder implementing `EmbedderPort` for the E5 model family.

    Encapsulates the mandatory E5 asymmetric prefixes (`"passage: "` for indexed
    documents and `"query: "` for search queries) and lazily loads the model on
    first use so bootstrapping does not incur unnecessary startup cost.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_E5_MODEL_NAME,
        batch_size: int = 64,
        show_progress_bar: bool = False,
    ) -> None:
        self._model_name = model_name
        self._batch_size = batch_size
        self._show_progress_bar = show_progress_bar
        self._model: SentenceTransformer | None = None

    def _get_model(self) -> SentenceTransformer:
        """Lazily import and initialize `SentenceTransformer` to keep CLI startup fast."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name)
        return self._model

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode document passages with the mandatory `"passage: "` prefix."""
        if not texts:
            return []

        prefixed = [f"passage: {text}" for text in texts]
        vectors: np.ndarray = self._get_model().encode(
            prefixed,
            batch_size=self._batch_size,
            show_progress_bar=self._show_progress_bar,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vectors.astype(np.float32).tolist()

    def embed_query(self, text: str) -> list[float]:
        """Encode a single search query with the mandatory `"query: "` prefix."""
        vector: np.ndarray = self._get_model().encode(
            f"query: {text}",
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vector.astype(np.float32).tolist()
