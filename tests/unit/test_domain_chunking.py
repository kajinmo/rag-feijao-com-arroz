"""Unit tests for overlapping and contextual text chunking."""

from __future__ import annotations

import pytest

from wiki_er.domain.chunking import build_contextual_chunks, chunk_text_with_overlap
from wiki_er.domain.models import WikiArticle


def test_chunk_text_with_overlap_returns_empty_for_blank_input() -> None:
    assert chunk_text_with_overlap("   \n\t  ") == []


def test_chunk_text_with_overlap_returns_single_chunk_for_short_text() -> None:
    text = "Fernanda Montenegro é uma atriz brasileira."
    assert chunk_text_with_overlap(text, chunk_size=200, chunk_overlap=50) == [text]


def test_chunk_text_with_overlap_preserves_word_boundaries_and_overlaps() -> None:
    words = [f"palavra{i}" for i in range(1, 31)]
    text = " ".join(words)

    chunks = chunk_text_with_overlap(text, chunk_size=60, chunk_overlap=20)

    assert len(chunks) > 2
    # Every chunk must contain whole words only (never sliced mid-word).
    for chunk in chunks:
        for token in chunk.split():
            assert token in words
    # Consecutive chunks should share overlapping content.
    assert any(word in chunks[1] for word in chunks[0].split()[-3:])


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [
        (0, 0),
        (-10, 0),
        (100, -1),
        (100, 100),
        (100, 150),
    ],
)
def test_chunk_text_with_overlap_validates_parameters(
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    with pytest.raises(ValueError):
        chunk_text_with_overlap("texto válido", chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def test_build_contextual_chunks_prepends_title_and_respects_max_chars() -> None:
    long_bio = " ".join(["biografia"] * 100)  # ~1000 chars
    article = WikiArticle(
        page_id=10,
        title="Simone Tebet",
        clean_text=long_bio,
        is_required_test_case=True,
    )

    chunks = build_contextual_chunks(
        article=article,
        starting_chunk_id=100,
        chunk_size=120,
        chunk_overlap=30,
        max_chars_per_article=250,
    )

    assert len(chunks) >= 2
    assert chunks[0].chunk_id == 100
    assert chunks[1].chunk_id == 101
    assert all(chunk.page_id == 10 for chunk in chunks)
    assert all(chunk.is_required_test_case is True for chunk in chunks)
    assert all(chunk.text.startswith("Título: Simone Tebet\n\n") for chunk in chunks)
