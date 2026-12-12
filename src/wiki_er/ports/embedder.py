"""Port for text embedding models (passages and search queries)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol


class EmbedderPort(Protocol):
    """Contract for encoding text into dense float vectors.

    Separating `embed_passages` and `embed_query` enforces asymmetric embedding
    rules (such as E5's mandatory `"passage: "` and `"query: "` prefixes) inside
    the adapter, so services never leak model-specific prompt details.
    """

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode a batch of document passages into dense float vectors."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Encode a single search query into a dense float vector."""
        ...
