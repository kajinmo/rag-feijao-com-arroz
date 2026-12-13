"""Silver -> Gold chunking and vector indexing use case via Dependency Injection."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from wiki_er.domain.chunking import build_contextual_chunks
from wiki_er.domain.models import TextChunk
from wiki_er.ports.article_store import ArticleRepositoryPort
from wiki_er.ports.embedder import EmbedderPort
from wiki_er.ports.vector_store import VectorStorePort

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IndexingSummary:
    """Execution statistics returned after Silver -> Gold indexing completes."""

    articles_processed: int
    chunks_indexed: int


class IndexingService:
    """Load Silver articles, build contextual chunks, compute embeddings, and index them.

    Notice that this service never adds model-specific prefixes (like E5's
    `"passage: "`); that responsibility is encapsulated inside `EmbedderPort`.
    """

    def __init__(
        self,
        article_repo: ArticleRepositoryPort,
        embedder: EmbedderPort,
        vector_store: VectorStorePort,
    ) -> None:
        self._article_repo = article_repo
        self._embedder = embedder
        self._vector_store = vector_store

    def run(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        max_chars_per_article: int = 8000,
    ) -> IndexingSummary:
        """Transform all Silver articles into indexed Gold vector chunks."""
        articles = self._article_repo.load_all()
        logger.info(
            "Starting Silver -> Gold indexing for %d articles (chunk_size=%d, overlap=%d)",
            len(articles),
            chunk_size,
            chunk_overlap,
        )

        all_chunks: list[TextChunk] = []
        next_chunk_id = 1
        for article in articles:
            article_chunks = build_contextual_chunks(
                article=article,
                starting_chunk_id=next_chunk_id,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                max_chars_per_article=max_chars_per_article,
            )
            all_chunks.extend(article_chunks)
            next_chunk_id += len(article_chunks)

        if not all_chunks:
            return IndexingSummary(
                articles_processed=len(articles),
                chunks_indexed=0,
            )

        texts = [chunk.text for chunk in all_chunks]
        logger.info("Embedding %d contextual chunks...", len(all_chunks))
        embeddings = self._embedder.embed_passages(texts)
        self._vector_store.save_chunks(all_chunks, embeddings)
        logger.info("Indexed %d chunks from %d articles.", len(all_chunks), len(articles))

        return IndexingSummary(
            articles_processed=len(articles),
            chunks_indexed=len(all_chunks),
        )
