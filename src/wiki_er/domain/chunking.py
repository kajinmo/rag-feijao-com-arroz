"""Pure domain logic for overlapping and contextual text chunking."""

from __future__ import annotations

from wiki_er.domain.models import TextChunk, WikiArticle


def chunk_text_with_overlap(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[str]:
    """Split text into overlapping chunks, preferring word boundaries over mid-word cuts.

    Args:
        text: Input prose to split.
        chunk_size: Maximum target character length per chunk (must be > 0).
        chunk_overlap: Number of trailing characters repeated in the next chunk
            to preserve context across boundaries (must satisfy 0 <= overlap < size).

    Returns:
        Ordered list of non-empty text chunks.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be non-negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    stripped = text.strip()
    if not stripped:
        return []

    chunks: list[str] = []
    start = 0
    text_len = len(stripped)

    while start < text_len:
        end = min(start + chunk_size, text_len)

        # Backtrack to the last space in the second half of the window so we
        # avoid slicing a word in half (e.g., "presid" | "ente").
        if end < text_len:
            boundary = stripped.rfind(" ", start + chunk_size // 2, end)
            if boundary != -1:
                end = boundary

        chunk = stripped[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break

        # Advance `start` while stepping back `chunk_overlap` characters so
        # sentences near boundaries remain intact in the following chunk.
        next_start = max(end - chunk_overlap, start + 1)

        # If stepping back landed in the middle of a word, snap forward to the
        # next space so the new chunk also begins cleanly on a word boundary.
        if next_start > start and stripped[next_start - 1] != " " and stripped[next_start] != " ":
            next_space = stripped.find(" ", next_start, end)
            if next_space != -1:
                next_start = next_space + 1

        start = next_start

    return chunks


def build_contextual_chunks(
    article: WikiArticle,
    starting_chunk_id: int = 1,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    max_chars_per_article: int = 8000,
) -> list[TextChunk]:
    """Convert a cleaned Wikipedia biography into contextual `TextChunk` objects.

    Prepends `Título: <article.title>` to every chunk so mid-article passages
    (e.g., "Em 2022 ela concorreu...") never lose the person's identity during
    vector search.
    """
    raw_text = article.clean_text
    if max_chars_per_article > 0:
        raw_text = raw_text[:max_chars_per_article]

    body_chunks = chunk_text_with_overlap(
        text=raw_text,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    result: list[TextChunk] = []
    for idx, body in enumerate(body_chunks):
        contextual_text = f"Título: {article.title}\n\n{body}"
        result.append(
            TextChunk(
                chunk_id=starting_chunk_id + idx,
                page_id=article.page_id,
                title=article.title,
                chunk_index=idx,
                text=contextual_text,
                is_required_test_case=article.is_required_test_case,
            )
        )

    return result
