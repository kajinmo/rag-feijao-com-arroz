"""Unit tests for ResolutionService using in-memory Fakes (end-to-end RAG without I/O)."""

from __future__ import annotations

import pytest

from tests.fakes import (
    FakeArticleRepository,
    FakeEmbedder,
    FakeEntityJudge,
    FakeSubjectRepository,
    FakeVectorStore,
)
from wiki_er.domain.models import (
    EntityVerdict,
    MatchOutcome,
    SearchMode,
    SubjectRecord,
    WikiArticle,
)
from wiki_er.services.indexing_service import IndexingService
from wiki_er.services.resolution_service import ResolutionService


def _build_indexed_store(embedder: FakeEmbedder) -> FakeVectorStore:
    articles = [
        WikiArticle(
            page_id=1,
            title="Silvio Santos",
            clean_text="Senor Abravanel, conhecido como Silvio Santos, empresário e apresentador do SBT.",
        ),
        WikiArticle(
            page_id=2,
            title="Roberto Carlos",
            clean_text="Roberto Carlos Braga é um cantor e compositor brasileiro da Jovem Guarda.",
        ),
        WikiArticle(
            page_id=3,
            title="Ayrton Senna",
            clean_text="Ayrton Senna da Silva foi um piloto brasileiro de Fórmula 1.",
        ),
    ]
    vector_store = FakeVectorStore()
    IndexingService(
        article_repo=FakeArticleRepository(articles),
        embedder=embedder,
        vector_store=vector_store,
    ).run()
    return vector_store


def test_resolution_service_resolves_stage_name_and_rejects_homonym() -> None:
    embedder = FakeEmbedder()
    vector_store = _build_indexed_store(embedder)

    subjects = [
        SubjectRecord(
            record_id="CUST-001",
            full_name="Senor Abravanel",
            cpf="111.111.111-11",
            context="Empresário e apresentador de TV fundador do SBT.",
            expected_wiki_title="Silvio Santos",
        ),
        SubjectRecord(
            record_id="CUST-010",
            full_name="Roberto Carlos Oliveira dos Santos",
            cpf="222.222.222-22",
            context="Cirurgião-dentista em Curitiba.",
            expected_wiki_title="",
        ),
    ]
    judge = FakeEntityJudge(
        verdicts_by_record_id={
            "CUST-001": EntityVerdict(
                is_match=True,
                matched_title="Silvio Santos",
                confidence_score=0.99,
                reasoning="Nome civil Senor Abravanel confirmado na biografia.",
            ),
            "CUST-010": EntityVerdict(
                is_match=False,
                matched_title=None,
                confidence_score=0.97,
                reasoning="Homônimo: dentista em Curitiba, não é o cantor.",
            ),
        }
    )

    service = ResolutionService(
        subject_repo=FakeSubjectRepository(subjects),
        embedder=embedder,
        vector_store=vector_store,
        judge=judge,
    )
    results = service.resolve_all(top_k=2)

    assert len(results) == 2

    # Case 1: Civil name -> Stage name (True Positive)
    assert results[0].outcome is MatchOutcome.TP
    assert results[0].verdict.matched_title == "Silvio Santos"
    assert results[0].retrieved_chunks[0].title == "Silvio Santos"

    # Case 2: Homonym trap (True Negative) - vector search retrieved the singer, judge rejected it!
    assert results[1].outcome is MatchOutcome.TN
    assert results[1].verdict.is_match is False
    assert any(chunk.title == "Roberto Carlos" for chunk in results[1].retrieved_chunks)
    assert len(judge.calls) == 2


def test_resolution_service_rejects_non_positive_top_k() -> None:
    service = ResolutionService(
        subject_repo=FakeSubjectRepository(),
        embedder=FakeEmbedder(),
        vector_store=FakeVectorStore(),
        judge=FakeEntityJudge(),
    )
    subject = SubjectRecord("CUST-1", "Teste", "000", "Contexto")
    with pytest.raises(ValueError, match="top_k"):
        service.resolve_one(subject, top_k=0)


def test_resolution_service_vector_mode_skips_lexical_search() -> None:
    embedder = FakeEmbedder()
    vector_store = _build_indexed_store(embedder)
    service = ResolutionService(
        subject_repo=FakeSubjectRepository(),
        embedder=embedder,
        vector_store=vector_store,
        judge=FakeEntityJudge(),
    )
    subject = SubjectRecord("CUST-1", "Ayrton Senna", "000", "Piloto de Fórmula 1")

    service.resolve_one(subject, top_k=2, search_mode=SearchMode.VECTOR)

    assert vector_store.vector_search_calls == 1
    assert vector_store.lexical_search_calls == 0


def test_resolution_service_hybrid_mode_queries_both_retrievers() -> None:
    embedder = FakeEmbedder()
    vector_store = _build_indexed_store(embedder)
    service = ResolutionService(
        subject_repo=FakeSubjectRepository(),
        embedder=embedder,
        vector_store=vector_store,
        judge=FakeEntityJudge(),
    )
    subject = SubjectRecord("CUST-1", "Ayrton Senna", "000", "Piloto de Fórmula 1")

    result = service.resolve_one(subject, top_k=2, search_mode=SearchMode.HYBRID)

    assert vector_store.vector_search_calls == 1
    assert vector_store.lexical_search_calls == 1
    assert result.retrieved_chunks[0].title == "Ayrton Senna"
