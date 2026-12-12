"""Concrete Gold vector store adapter backed by DuckDB (`FLOAT[N]` + cosine similarity)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa

from wiki_er.domain.models import RetrievedChunk, TextChunk


class DuckDBVectorStore:
    """Persist contextual chunks as native DuckDB `FLOAT[N]` arrays and run Top-K search.

    Maintains 100% schema compatibility with the Epic 1 Gold table (`wiki_chunks`)
    so existing `.duckdb` files can be queried immediately without re-embedding.
    """

    def __init__(
        self,
        db_path: Path,
        embedding_dim: int = 384,
        table_name: str = "wiki_chunks",
    ) -> None:
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive integer.")
        self._db_path = db_path
        self._embedding_dim = embedding_dim
        self._table_name = table_name

    def save_chunks(
        self,
        chunks: Sequence[TextChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        """Write chunks and dense float vectors into DuckDB via Arrow `FixedSizeListArray`."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length.")
        if not chunks:
            return

        matrix = np.asarray(embeddings, dtype=np.float32)
        expected_shape = (len(chunks), self._embedding_dim)
        if matrix.shape != expected_shape:
            raise ValueError(
                f"Unexpected embeddings shape {matrix.shape}; expected {expected_shape}."
            )

        # Pack vectors into an Arrow FixedSizeListArray so DuckDB stores them as
        # native `FLOAT[N]`, required by `array_cosine_similarity()`.
        flat_values = pa.array(matrix.reshape(-1), type=pa.float32())
        embedding_arrow = pa.FixedSizeListArray.from_arrays(flat_values, self._embedding_dim)

        arrow_table = pa.table(
            {
                "chunk_id": pa.array([c.chunk_id for c in chunks], type=pa.int32()),
                "page_id": pa.array([c.page_id for c in chunks], type=pa.int64()),
                "title": pa.array([c.title for c in chunks], type=pa.string()),
                "chunk_index": pa.array([c.chunk_index for c in chunks], type=pa.int32()),
                "chunk_text": pa.array([c.text for c in chunks], type=pa.string()),
                "is_required_test_case": pa.array(
                    [c.is_required_test_case for c in chunks], type=pa.bool_()
                ),
                "embedding": embedding_arrow,
            }
        )

        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with duckdb.connect(str(self._db_path)) as con:
            con.register("gold_arrow_table", arrow_table)
            con.execute(
                f"CREATE OR REPLACE TABLE {self._table_name} AS SELECT * FROM gold_arrow_table"
            )

    def search_top_k(
        self,
        query_embedding: Sequence[float],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Run exact cosine similarity search in DuckDB and return Top-K `RetrievedChunk`s."""
        if not self._db_path.exists():
            raise FileNotFoundError(f"Gold DuckDB database not found at: {self._db_path}")
        if len(query_embedding) != self._embedding_dim:
            raise ValueError(
                f"Expected query_embedding of length {self._embedding_dim}, "
                f"got {len(query_embedding)}."
            )

        sql = f"""
            SELECT
                title,
                chunk_index,
                chunk_text,
                array_cosine_similarity(
                    embedding,
                    CAST(? AS FLOAT[{self._embedding_dim}])
                ) AS similarity
            FROM {self._table_name}
            ORDER BY similarity DESC
            LIMIT ?
        """
        with duckdb.connect(str(self._db_path), read_only=True) as con:
            rows = con.execute(sql, [list(query_embedding), top_k]).fetchall()

        return [
            RetrievedChunk(
                title=str(row[0]),
                chunk_index=int(row[1]),
                chunk_text=str(row[2]),
                similarity=float(row[3]),
            )
            for row in rows
        ]
