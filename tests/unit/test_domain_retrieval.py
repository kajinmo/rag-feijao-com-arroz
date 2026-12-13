"""Unit tests for pure domain Reciprocal Rank Fusion (RRF) retrieval logic."""

from __future__ import annotations

import pytest

from wiki_er.domain.models import RetrievedChunk
from wiki_er.domain.retrieval import reciprocal_rank_fusion


def _chunk(title: str, idx: int = 0, score: float = 0.5) -> RetrievedChunk:
    return RetrievedChunk(
        title=title,
        chunk_index=idx,
        chunk_text=f"Text for {title} #{idx}",
        similarity=score,
    )


def test_rrf_boosts_chunk_present_in_both_retrievers() -> None:
    # "Roberto Carlos (futebolista)" is #2 in both lists, while each #1 appears in only one list.
    vector_hits = [
        _chunk("Roberto Carlos", idx=0, score=0.92),
        _chunk("Roberto Carlos (futebolista)", idx=0, score=0.88),
    ]
    lexical_hits = [
        _chunk("Carlos Roberto", idx=0, score=18.5),
        _chunk("Roberto Carlos (futebolista)", idx=0, score=14.0),
    ]

    fused = reciprocal_rank_fusion(vector_hits, lexical_hits, top_k=3, rrf_k=60)

    assert len(fused) == 3
    assert fused[0].title == "Roberto Carlos (futebolista)"
    assert fused[0].similarity == pytest.approx(2.0 / 62.0)


def test_rrf_handles_empty_lexical_hits_gracefully() -> None:
    vector_hits = [_chunk("Ayrton Senna", idx=0), _chunk("Silvio Santos", idx=0)]

    fused = reciprocal_rank_fusion(vector_hits, lexical_hits=[], top_k=2, rrf_k=60)

    assert [c.title for c in fused] == ["Ayrton Senna", "Silvio Santos"]
    assert fused[0].similarity == pytest.approx(1.0 / 61.0)
    assert fused[1].similarity == pytest.approx(1.0 / 62.0)


def test_rrf_deduplicates_identical_chunk_within_same_list() -> None:
    vector_hits = [_chunk("Daniel Vorcaro", idx=0), _chunk("Daniel Vorcaro", idx=0)]

    fused = reciprocal_rank_fusion(vector_hits, lexical_hits=[], top_k=5, rrf_k=60)

    assert len(fused) == 1
    assert fused[0].similarity == pytest.approx(1.0 / 61.0)


def test_rrf_respects_top_k_and_validates_arguments() -> None:
    hits = [_chunk(f"Person {i}") for i in range(5)]
    assert len(reciprocal_rank_fusion(hits, [], top_k=2)) == 2

    with pytest.raises(ValueError, match="top_k"):
        reciprocal_rank_fusion(hits, [], top_k=0)

    with pytest.raises(ValueError, match="rrf_k"):
        reciprocal_rank_fusion(hits, [], top_k=2, rrf_k=0)
