"""Port for storing contextual chunks with vectors and running Top-K similarity search."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from wiki_er.domain.models import RetrievedChunk, TextChunk


class VectorStorePort(Protocol):
    """Contract for persisting indexed chunks and retrieving Top-K matches."""

    def save_chunks(
        self,
        chunks: Sequence[TextChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        """Persist chunks alongside their corresponding dense embedding vectors."""
        ...

    def search_top_k(
        self,
        query_embedding: Sequence[float],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Return the Top-K most similar chunks ordered by descending similarity."""
        ...

    def search_lexical(
        self,
        query_text: str,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Return the Top-K chunks matching `query_text` via lexical search (e.g., BM25/FTS)."""
        ...
