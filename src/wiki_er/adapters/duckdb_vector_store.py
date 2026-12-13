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
            self._create_fts_index(con)

    @staticmethod
    def _load_fts_extension(con: duckdb.DuckDBPyConnection) -> None:
        """Load DuckDB's Full-Text Search (BM25) extension, installing it once if needed."""
        try:
            con.execute("LOAD fts")
        except duckdb.Error:
            con.execute("INSTALL fts")
            con.execute("LOAD fts")

    def _fts_schema_name(self) -> str:
        """Return the schema name DuckDB generates for this table's FTS index."""
        return f"fts_main_{self._table_name}"

    def _create_fts_index(self, con: duckdb.DuckDBPyConnection) -> None:
        """Build a Portuguese-aware BM25 full-text index on `title` and `chunk_text`."""
        self._load_fts_extension(con)
        # Use Portuguese Snowball stemming + accent/case folding so queries like
        # "selecao" match "seleção" and proper nouns match regardless of casing.
        con.execute(
            f"PRAGMA create_fts_index("
            f"'{self._table_name}', 'chunk_id', 'title', 'chunk_text', "
            f"stemmer='portuguese', stopwords='none', strip_accents=1, lower=1, overwrite=1)"
        )

    def _has_fts_index(self, con: duckdb.DuckDBPyConnection) -> bool:
        """Return True if the FTS index schema already exists in the DuckDB file."""
        row = con.execute(
            "SELECT 1 FROM information_schema.schemata WHERE schema_name = ?",
            [self._fts_schema_name()],
        ).fetchone()
        return row is not None

    def _ensure_fts_index_exists(self) -> None:
        """Build the FTS index on demand for legacy Gold DBs created before Epic 3."""
        with duckdb.connect(str(self._db_path), read_only=True) as con:
            if self._has_fts_index(con):
                return
        with duckdb.connect(str(self._db_path)) as con:
            self._create_fts_index(con)

    def search_top_k(
        self,
        query_embedding: Sequence[float],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Run exact cosine similarity search in DuckDB and return Top-K `RetrievedChunk`s."""
        if not self._db_path.exists():
            raise FileNotFoundError(f"Gold DuckDB database not found at: {self._db_path}")
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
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

    def search_lexical(
        self,
        query_text: str,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Run BM25 full-text search in DuckDB over `title` and `chunk_text`."""
        if not self._db_path.exists():
            raise FileNotFoundError(f"Gold DuckDB database not found at: {self._db_path}")
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        cleaned_query = query_text.strip()
        if not cleaned_query:
            return []

        self._ensure_fts_index_exists()
        fts_schema = self._fts_schema_name()

        # Use a CTE because DuckDB 2.x disallows filtering directly on a
        # table-macro alias (`match_bm25`) inside the same WHERE clause.
        sql = f"""
            WITH scored AS (
                SELECT
                    title,
                    chunk_index,
                    chunk_text,
                    {fts_schema}.match_bm25(chunk_id, ?) AS bm25_score
                FROM {self._table_name}
            )
            SELECT title, chunk_index, chunk_text, bm25_score
            FROM scored
            WHERE bm25_score IS NOT NULL
            ORDER BY bm25_score DESC
            LIMIT ?
        """
        with duckdb.connect(str(self._db_path), read_only=True) as con:
            self._load_fts_extension(con)
            rows = con.execute(sql, [cleaned_query, top_k]).fetchall()

        return [
            RetrievedChunk(
                title=str(row[0]),
                chunk_index=int(row[1]),
                chunk_text=str(row[2]),
                similarity=float(row[3]),
            )
            for row in rows
        ]
