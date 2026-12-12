"""RAG Entity Resolution use case orchestrated via Dependency Injection."""

from __future__ import annotations

from wiki_er.domain.evaluation import classify_outcome
from wiki_er.domain.models import ResolutionResult, SubjectRecord
from wiki_er.ports.embedder import EmbedderPort
from wiki_er.ports.judge import EntityJudgePort
from wiki_er.ports.subject_store import SubjectRepositoryPort
from wiki_er.ports.vector_store import VectorStorePort


class ResolutionService:
    """Resolve internal subject records against indexed Wikipedia biography chunks.

    Exposes both `resolve_one` (ideal for real-time APIs or single-record checks)
    and `resolve_all` (ideal for batch evaluation pipelines).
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

    def resolve_one(self, subject: SubjectRecord, top_k: int = 5) -> ResolutionResult:
        """Run RAG retrieval + Judge evaluation for a single subject record."""
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        query_embedding = self._embedder.embed_query(subject.query_text)
        retrieved_chunks = self._vector_store.search_top_k(
            query_embedding=query_embedding,
            top_k=top_k,
        )
        verdict = self._judge.judge(
            subject=subject,
            retrieved_chunks=retrieved_chunks,
        )
        outcome = classify_outcome(subject.expected_wiki_title, verdict)

        return ResolutionResult(
            subject=subject,
            retrieved_chunks=tuple(retrieved_chunks),
            verdict=verdict,
            outcome=outcome,
        )

    def resolve_all(self, top_k: int = 5) -> list[ResolutionResult]:
        """Load all subjects from the repository and resolve each one."""
        subjects = self._subject_repo.load_all()
        return [self.resolve_one(subject, top_k=top_k) for subject in subjects]
