"""Unit tests for IndexingService using in-memory Fakes."""

from __future__ import annotations

from tests.fakes import FakeArticleRepository, FakeEmbedder, FakeVectorStore
from wiki_er.domain.models import WikiArticle
from wiki_er.services.indexing_service import IndexingService


def test_indexing_service_chunks_embeds_and_stores_articles() -> None:
    articles = [
        WikiArticle(
            page_id=1,
            title="Silvio Santos",
            clean_text="Senor Abravanel, conhecido como Silvio Santos, foi apresentador e empresário. " * 6,
            is_required_test_case=True,
        ),
        WikiArticle(
            page_id=2,
            title="Ayrton Senna",
            clean_text="Ayrton Senna da Silva foi um piloto brasileiro tricampeão mundial de Fórmula 1.",
            is_required_test_case=True,
        ),
    ]
    article_repo = FakeArticleRepository(initial_articles=articles)
    embedder = FakeEmbedder()
    vector_store = FakeVectorStore()

    service = IndexingService(
        article_repo=article_repo,
        embedder=embedder,
        vector_store=vector_store,
    )
    summary = service.run(chunk_size=150, chunk_overlap=30, max_chars_per_article=500)

    assert summary.articles_processed == 2
    assert summary.chunks_indexed > 2
    assert vector_store.count == summary.chunks_indexed
    # Every passage sent to the embedder must include the contextual title header.
    assert all(p.startswith("Título: ") for p in embedder.embedded_passages)


def test_indexing_service_handles_empty_article_repository() -> None:
    service = IndexingService(
        article_repo=FakeArticleRepository(),
        embedder=FakeEmbedder(),
        vector_store=FakeVectorStore(),
    )
    summary = service.run()

    assert summary.articles_processed == 0
    assert summary.chunks_indexed == 0
