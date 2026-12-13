"""Pure domain retrieval rules: Reciprocal Rank Fusion (RRF) for hybrid search.

Reciprocal Rank Fusion combines ranked candidate lists from heterogeneous
retrievers (e.g., dense cosine similarity and sparse BM25/FTS lexical search)
using only each document's rank position, avoiding raw score scale mismatches.
"""

from __future__ import annotations

from collections.abc import Sequence

from wiki_er.domain.models import RetrievedChunk

DEFAULT_RRF_K = 60


def reciprocal_rank_fusion(
    vector_hits: Sequence[RetrievedChunk],
    lexical_hits: Sequence[RetrievedChunk],
    top_k: int = 5,
    rrf_k: int = DEFAULT_RRF_K,
) -> list[RetrievedChunk]:
    """Fuse dense vector and lexical hits into a single Top-K ranking via RRF.

    Formula:
        RRF(d) = sum(1 / (rrf_k + rank_r(d)))  for each retriever list r containing d

    Chunks are uniquely identified by `(title, chunk_index)`. The returned
    `RetrievedChunk.similarity` field stores the fused RRF score so downstream
    consumers (e.g., prompt builders and judges) keep the exact same model.
    """
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer.")
    if rrf_k <= 0:
        raise ValueError("rrf_k must be a positive integer.")

    scores: dict[tuple[str, int], float] = {}
    best_ranks: dict[tuple[str, int], int] = {}
    chunks_by_key: dict[tuple[str, int], RetrievedChunk] = {}

    for ranked_list in (vector_hits, lexical_hits):
        # Track seen keys within a single list so duplicate inputs cannot double-count.
        seen_in_list: set[tuple[str, int]] = set()
        for rank, chunk in enumerate(ranked_list, start=1):
            key = (chunk.title, chunk.chunk_index)
            if key in seen_in_list:
                continue
            seen_in_list.add(key)

            scores[key] = scores.get(key, 0.0) + (1.0 / (rrf_k + rank))
            if key not in best_ranks or rank < best_ranks[key]:
                best_ranks[key] = rank
            if key not in chunks_by_key:
                chunks_by_key[key] = chunk

    # Sort by descending RRF score; break ties deterministically by best rank, then key.
    ranked_keys = sorted(
        scores.keys(),
        key=lambda key: (-scores[key], best_ranks[key], key[0], key[1]),
    )

    return [
        RetrievedChunk(
            title=chunks_by_key[key].title,
            chunk_index=chunks_by_key[key].chunk_index,
            chunk_text=chunks_by_key[key].chunk_text,
            similarity=scores[key],
        )
        for key in ranked_keys[:top_k]
    ]
