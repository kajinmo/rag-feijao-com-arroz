"""RAG Entity Resolution use case orchestrated via Dependency Injection."""

from __future__ import annotations

import logging

from wiki_er.domain.evaluation import classify_outcome
from wiki_er.domain.models import ResolutionResult, RetrievedChunk, SearchMode, SubjectRecord
from wiki_er.domain.retrieval import DEFAULT_RRF_K, reciprocal_rank_fusion
from wiki_er.ports.embedder import EmbedderPort
from wiki_er.ports.judge import EntityJudgePort
from wiki_er.ports.subject_store import SubjectRepositoryPort
from wiki_er.ports.vector_store import VectorStorePort

logger = logging.getLogger(__name__)


class ResolutionService:
    """Resolve internal subject records against indexed Wikipedia biography chunks.

    Exposes both `resolve_one` (ideal for real-time APIs or single-record checks)
    and `resolve_all` (ideal for batch evaluation pipelines), supporting both
    dense vector-only retrieval and hybrid (vector + lexical RRF) retrieval.
    """

    def __init__(
        self,
        subject_repo: SubjectRepositoryPort,
        embedder: EmbedderPort,
        vector_store: VectorStorePort,
        judge: EntityJudgePort,
    ) -> None:
        self._subject_repo = subject_repo
        self._embedder = embedder
        self._vector_store = vector_store
        self._judge = judge

    def _retrieve_candidates(
        self,
        subject: SubjectRecord,
        top_k: int,
        search_mode: SearchMode,
        candidate_multiplier: int,
        rrf_k: int,
    ) -> list[RetrievedChunk]:
        """Retrieve Top-K candidate chunks using either vector-only or hybrid RRF search."""
        query_embedding = self._embedder.embed_query(subject.query_text)

        if search_mode is SearchMode.VECTOR:
            return self._vector_store.search_top_k(
                query_embedding=query_embedding,
                top_k=top_k,
            )

        # Fetch a wider pool from each retriever before fusing so chunks ranked
        # just outside Top-K in one retriever can rise via cross-list agreement.
        candidate_k = top_k * candidate_multiplier
        vector_hits = self._vector_store.search_top_k(
            query_embedding=query_embedding,
            top_k=candidate_k,
        )
        lexical_hits = self._vector_store.search_lexical(
            query_text=subject.query_text,
            top_k=candidate_k,
        )
        return reciprocal_rank_fusion(
            vector_hits=vector_hits,
            lexical_hits=lexical_hits,
            top_k=top_k,
            rrf_k=rrf_k,
        )

    def resolve_one(
        self,
        subject: SubjectRecord,
        top_k: int = 5,
        search_mode: SearchMode = SearchMode.HYBRID,
        candidate_multiplier: int = 3,
        rrf_k: int = DEFAULT_RRF_K,
    ) -> ResolutionResult:
        """Run RAG retrieval + Judge evaluation for a single subject record."""
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        if candidate_multiplier <= 0:
            raise ValueError("candidate_multiplier must be a positive integer.")

        retrieved_chunks = self._retrieve_candidates(
            subject=subject,
            top_k=top_k,
            search_mode=search_mode,
            candidate_multiplier=candidate_multiplier,
            rrf_k=rrf_k,
        )
        verdict = self._judge.judge(
            subject=subject,
            retrieved_chunks=retrieved_chunks,
        )
        outcome = classify_outcome(subject.expected_wiki_title, verdict)
        logger.info(
            "Resolved %s (%s) via %s -> outcome=%s matched=%r conf=%.2f",
            subject.record_id,
            subject.full_name,
            search_mode.value,
            outcome.value,
            verdict.matched_title,
            verdict.confidence_score,
        )

        return ResolutionResult(
            subject=subject,
            retrieved_chunks=tuple(retrieved_chunks),
            verdict=verdict,
            outcome=outcome,
        )

    def resolve_all(
        self,
        top_k: int = 5,
        search_mode: SearchMode = SearchMode.HYBRID,
    ) -> list[ResolutionResult]:
        """Load all subjects from the repository and resolve each one."""
        subjects = self._subject_repo.load_all()
        return [
            self.resolve_one(subject, top_k=top_k, search_mode=search_mode)
            for subject in subjects
        ]
