"""Concrete Silver article repository backed by PyArrow Parquet."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from wiki_er.domain.models import WikiArticle

# Explicit Parquet schema avoids type inference surprises and documents the Silver contract.
SILVER_SCHEMA = pa.schema(
    [
        ("page_id", pa.int64()),
        ("title", pa.string()),
        ("clean_text", pa.string()),
        ("char_count", pa.int32()),
        ("is_required_test_case", pa.bool_()),
    ]
)


class ParquetArticleRepository:
    """Persist and load cleaned Silver Wikipedia articles in Snappy-compressed Parquet."""

    def __init__(self, parquet_path: Path) -> None:
        self._parquet_path = parquet_path

    def save(self, articles: Sequence[WikiArticle]) -> None:
        """Write articles to Parquet using the explicit `SILVER_SCHEMA`."""
        self._parquet_path.parent.mkdir(parents=True, exist_ok=True)
        rows = [
            {
                "page_id": article.page_id,
                "title": article.title,
                "clean_text": article.clean_text,
                "char_count": article.char_count,
                "is_required_test_case": article.is_required_test_case,
            }
            for article in articles
        ]
        table = pa.Table.from_pylist(rows, schema=SILVER_SCHEMA)
        pq.write_table(table, self._parquet_path, compression="snappy")

    def load_all(self) -> list[WikiArticle]:
        """Read all persisted Silver articles from Parquet into domain `WikiArticle` objects."""
        if not self._parquet_path.exists():
            raise FileNotFoundError(f"Silver Parquet not found at: {self._parquet_path}")

        table = pq.read_table(self._parquet_path)
        return [
            WikiArticle(
                page_id=int(row["page_id"]),
                title=str(row["title"]),
                clean_text=str(row["clean_text"]),
                is_required_test_case=bool(row["is_required_test_case"]),
            )
            for row in table.to_pylist()
        ]
