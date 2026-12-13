"""In-memory Fakes implementing all port protocols for fast, offline unit tests.

Notice that none of these classes inherit from `typing.Protocol` or any ABC:
Python's structural typing matches them automatically because they expose the
exact methods and signatures required by `wiki_er.ports`.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterator, Sequence

from wiki_er.domain.models import (
    EntityVerdict,
    RawWikiPage,
    RetrievedChunk,
    SubjectRecord,
    TextChunk,
    WikiArticle,
)
from wiki_er.domain.wiki_rules import normalize_plain_text, strip_noise_sections


class FakeWikiSource:
    """In-memory Wikipedia dump supporting both sequential streaming and title lookup."""

    def __init__(
        self,
        stream_pages: Sequence[RawWikiPage] = (),
        indexed_pages: Sequence[RawWikiPage] = (),
    ) -> None:
        self._stream_pages = list(stream_pages)
        self._indexed_by_title = {page.title: page for page in indexed_pages}
        self.fetched_title_requests: list[set[str]] = []

    def iter_pages(self) -> Iterator[RawWikiPage]:
        """Yield raw pages lazily from an in-memory list."""
        yield from self._stream_pages

    def fetch_pages_by_titles(self, titles: set[str]) -> list[RawWikiPage]:
        """Simulate multistream index seek via an in-memory dictionary lookup."""
        self.fetched_title_requests.append(set(titles))
        return [
            self._indexed_by_title[title]
            for title in sorted(titles)
            if title in self._indexed_by_title
        ]


class FakeWikitextCleaner:
    """Lightweight Wikitext cleaner using pure regex instead of `mwparserfromhell`."""

    _TEMPLATE_PATTERN = re.compile(r"\{\{.*?\}\}", flags=re.DOTALL)
    _LINK_PATTERN = re.compile(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]")

    def clean(self, raw_wikitext: str) -> str:
        """Strip noise sections, templates, and wiki links in pure Python."""
        trimmed = strip_noise_sections(raw_wikitext)
        no_templates = self._TEMPLATE_PATTERN.sub("", trimmed)
        plain = self._LINK_PATTERN.sub(r"\1", no_templates)
        return normalize_plain_text(plain)


class FakeArticleRepository:
    """In-memory Silver repository replacing PyArrow Parquet files."""

    def __init__(self, initial_articles: Sequence[WikiArticle] = ()) -> None:
        self.articles: list[WikiArticle] = list(initial_articles)

    def save(self, articles: Sequence[WikiArticle]) -> None:
        """Overwrite stored articles in memory."""
        self.articles = list(articles)

    def load_all(self) -> list[WikiArticle]:
        """Return a copy of all stored articles."""
        return list(self.articles)


class FakeEmbedder:
    """Deterministic, zero-dependency bag-of-words hashing embedder (pure Python).

    Produces L2-normalized fixed-dimension vectors so `FakeVectorStore` can
    compute real cosine similarity in milliseconds without loading an ML model.
    """

    def __init__(self, dim: int = 32) -> None:
        self._dim = dim
        self.embedded_passages: list[str] = []
        self.embedded_queries: list[str] = []

    def _encode(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        tokens = re.findall(r"[a-zA-ZÀ-ÿ0-9]+", text.lower())
        for token in tokens:
            digest = hashlib.md5(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "little") % self._dim
            vec[bucket] += 1.0

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode passages deterministically and record the inputs for inspection."""
        self.embedded_passages.extend(texts)
        return [self._encode(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        """Encode a search query deterministically and record the input."""
        self.embedded_queries.append(text)
        return self._encode(text)


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two dense float vectors in pure Python."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class FakeVectorStore:
    """In-memory vector store replacing DuckDB with pure-Python cosine and lexical search."""

    def __init__(self) -> None:
        self._items: list[tuple[TextChunk, list[float]]] = []
        self.vector_search_calls: int = 0
        self.lexical_search_calls: int = 0

    @property
    def count(self) -> int:
        """Return the number of indexed chunks currently stored in memory."""
        return len(self._items)

    def save_chunks(
        self,
        chunks: Sequence[TextChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        """Store chunks alongside their embeddings in memory."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length.")
        self._items = [
            (chunk, [float(v) for v in emb])
            for chunk, emb in zip(chunks, embeddings, strict=True)
        ]

    def search_top_k(
        self,
        query_embedding: Sequence[float],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Rank stored chunks by descending cosine similarity and return Top-K."""
        self.vector_search_calls += 1
        scored = [
            (
                _cosine_similarity(query_embedding, emb),
                chunk,
            )
            for chunk, emb in self._items
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)

        return [
            RetrievedChunk(
                title=chunk.title,
                chunk_index=chunk.chunk_index,
                chunk_text=chunk.text,
                similarity=score,
            )
            for score, chunk in scored[:top_k]
        ]

    def search_lexical(
        self,
        query_text: str,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Rank stored chunks by simple lowercase token overlap (in-memory BM25 substitute)."""
        self.lexical_search_calls += 1
        query_tokens = set(re.findall(r"[a-zA-ZÀ-ÿ0-9]+", query_text.lower()))
        if not query_tokens:
            return []

        scored: list[tuple[float, TextChunk]] = []
        for chunk, _ in self._items:
            doc_tokens = set(
                re.findall(r"[a-zA-ZÀ-ÿ0-9]+", f"{chunk.title} {chunk.text}".lower())
            )
            overlap = len(query_tokens & doc_tokens)
            if overlap > 0:
                scored.append((float(overlap), chunk))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            RetrievedChunk(
                title=chunk.title,
                chunk_index=chunk.chunk_index,
                chunk_text=chunk.text,
                similarity=score,
            )
            for score, chunk in scored[:top_k]
        ]


class FakeSubjectRepository:
    """In-memory subject repository replacing the CSV file."""

    def __init__(self, subjects: Sequence[SubjectRecord] = ()) -> None:
        self._subjects = list(subjects)

    def load_all(self) -> list[SubjectRecord]:
        """Return all configured subject records."""
        return list(self._subjects)


class FakeEntityJudge:
    """Deterministic in-memory judge replacing the Google Gemini API."""

    def __init__(
        self,
        verdicts_by_record_id: dict[str, EntityVerdict] | None = None,
    ) -> None:
        self._verdicts = dict(verdicts_by_record_id or {})
        self.calls: list[tuple[SubjectRecord, list[RetrievedChunk]]] = []

    def judge(
        self,
        subject: SubjectRecord,
        retrieved_chunks: Sequence[RetrievedChunk],
    ) -> EntityVerdict:
        """Return a preconfigured verdict and record the call for assertions."""
        chunks_list = list(retrieved_chunks)
        self.calls.append((subject, chunks_list))

        if subject.record_id in self._verdicts:
            return self._verdicts[subject.record_id]

        return EntityVerdict(
            is_match=False,
            matched_title=None,
            confidence_score=0.9,
            reasoning="Default fake non-match verdict.",
        )
