"""Domain models (Entities and Value Objects) for Entity Resolution.

All types in this module are pure, immutable Python dataclasses with zero
dependencies on external libraries (no DuckDB, PyArrow, Pydantic, or GenAI).
Using `frozen=True` prevents accidental mutation as objects flow across layers.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


@dataclass(frozen=True)
class RawWikiPage:
    """Raw Wikipedia page extracted from the Bronze XML dump before filtering."""

    page_id: int
    title: str
    namespace: str
    is_redirect: bool
    wikitext: str


@dataclass(frozen=True)
class WikiArticle:
    """Cleaned Wikipedia biography stored in the Silver layer."""

    page_id: int
    title: str
    clean_text: str
    is_required_test_case: bool = False

    @property
    def char_count(self) -> int:
        """Return the length of the cleaned biography text."""
        return len(self.clean_text)


@dataclass(frozen=True)
class TextChunk:
    """Contextual text chunk derived from a Wikipedia biography for vector indexing."""

    chunk_id: int
    page_id: int
    title: str
    chunk_index: int
    text: str
    is_required_test_case: bool = False


@dataclass(frozen=True)
class SubjectRecord:
    """Internal person record (KYC subject) to be resolved against Wikipedia."""

    record_id: str
    full_name: str
    cpf: str
    context: str
    expected_wiki_title: str = ""

    @property
    def query_text(self) -> str:
        """Combine full name and cadastral context into a single search query."""
        return f"{self.full_name}. {self.context}".strip()


@dataclass(frozen=True)
class RetrievedChunk:
    """Wikipedia chunk returned by similarity search along with its cosine score."""

    title: str
    chunk_index: int
    chunk_text: str
    similarity: float


@dataclass(frozen=True)
class EntityVerdict:
    """Final decision made by the Entity Judge for a single subject record."""

    is_match: bool
    matched_title: str | None
    confidence_score: float
    reasoning: str

    def __post_init__(self) -> None:
        """Enforce domain invariants immediately upon instantiation."""
        if not 0.0 <= self.confidence_score <= 1.0:
            raise ValueError(
                f"confidence_score must be between 0.0 and 1.0, got {self.confidence_score}."
            )
        if not self.is_match and self.matched_title is not None:
            raise ValueError(
                "matched_title must be None when is_match is False."
            )
        if self.is_match and not (self.matched_title and self.matched_title.strip()):
            raise ValueError(
                "matched_title must be a non-empty string when is_match is True."
            )


class SearchMode(str, Enum):
    """Retrieval strategy used to fetch candidate Wikipedia chunks."""

    VECTOR = "vector"
    HYBRID = "hybrid"


class MatchOutcome(str, Enum):
    """Evaluation classification comparing a judge verdict against ground truth."""

    TP = "TP"
    TN = "TN"
    FP = "FP"
    FN = "FN"
    WRONG_ENTITY = "WRONG_ENTITY"


@dataclass(frozen=True)
class ResolutionResult:
    """End-to-end outcome of resolving one subject record."""

    subject: SubjectRecord
    retrieved_chunks: tuple[RetrievedChunk, ...]
    verdict: EntityVerdict
    outcome: MatchOutcome


@dataclass(frozen=True)
class EvaluationMetrics:
    """Formal Entity Resolution quality metrics computed over a batch of results."""

    total: int
    tp: int
    tn: int
    fp: int
    fn: int
    wrong_entity: int
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    fpr: float
