"""Composition Root (CLI entrypoint) for Silver -> Gold chunking and vectorization."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from rich.console import Console
from rich.table import Table

from wiki_er.adapters.duckdb_vector_store import DuckDBVectorStore
from wiki_er.adapters.e5_embedder import DEFAULT_E5_DIM, DEFAULT_E5_MODEL_NAME, E5LocalEmbedder
from wiki_er.adapters.parquet_store import ParquetArticleRepository
from wiki_er.services.indexing_service import IndexingService

console = Console()


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the Silver -> Gold indexing entrypoint."""
    parser = argparse.ArgumentParser(
        description="Chunk Silver biographies, compute local E5 embeddings, and save to Gold DuckDB."
    )
    parser.add_argument(
        "--silver-path",
        type=Path,
        default=Path("data/silver/wiki_people.parquet"),
    )
    parser.add_argument(
        "--gold-db-path",
        type=Path,
        default=Path("data/gold/wiki_vectors.duckdb"),
    )
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--chunk-overlap", type=int, default=150)
    parser.add_argument("--max-chars", type=int, default=8000)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    """Wire real Silver/Gold adapters into `IndexingService` and build the vector store."""
    args = parse_args()
    start_time = time.perf_counter()

    # Composition Root: instantiate real adapters and inject them into the service.
    article_repo = ParquetArticleRepository(parquet_path=args.silver_path)
    embedder = E5LocalEmbedder(
        model_name=DEFAULT_E5_MODEL_NAME,
        batch_size=args.batch_size,
        show_progress_bar=True,
    )
    vector_store = DuckDBVectorStore(
        db_path=args.gold_db_path,
        embedding_dim=DEFAULT_E5_DIM,
    )

    service = IndexingService(
        article_repo=article_repo,
        embedder=embedder,
        vector_store=vector_store,
    )

    console.print("[bold cyan]Starting Silver -> Gold Indexing (Hexagonal)[/bold cyan]")
    summary = service.run(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        max_chars_per_article=args.max_chars,
    )
    elapsed = time.perf_counter() - start_time

    table = Table(title="Silver -> Gold Indexing Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold")
    table.add_row("Articles processed", f"{summary.articles_processed:,}")
    table.add_row("Chunks indexed in DuckDB", f"{summary.chunks_indexed:,}")
    table.add_row("Gold DB path", str(args.gold_db_path))
    table.add_row("Elapsed time", f"{elapsed:.2f} s")
    console.print(table)


if __name__ == "__main__":
    main()
