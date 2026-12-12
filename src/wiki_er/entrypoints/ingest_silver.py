"""Composition Root (CLI entrypoint) for Bronze -> Silver Wikipedia ingestion."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from wiki_er.adapters.parquet_store import ParquetArticleRepository
from wiki_er.adapters.wiki_xml_source import WikiMultistreamXmlSource
from wiki_er.adapters.wikitext_cleaner import MwParserWikitextCleaner
from wiki_er.services.ingestion_service import IngestionService

console = Console()

# Default required test titles matching the simulated internal subject base.
DEFAULT_REQUIRED_TITLES: set[str] = {
    "Daniel Vorcaro",
    "Gugu Liberato",
    "Roberto Carlos",
    "Roberto Carlos (futebolista)",
    "Simone Tebet",
    "Silvio Santos",
    "Ayrton Senna",
    "Fernanda Montenegro",
}


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the Bronze -> Silver ingestion entrypoint."""
    load_dotenv()
    default_dump = Path(
        os.getenv(
            "WIKI_DUMP_PATH",
            "data/bronze/ptwiki-latest-pages-articles-multistream.xml.bz2",
        )
    )
    default_index = Path(
        os.getenv(
            "WIKI_INDEX_PATH",
            "data/bronze/ptwiki-latest-pages-articles-multistream-index.txt.bz2",
        )
    )

    parser = argparse.ArgumentParser(
        description="Ingest Portuguese Wikipedia biographies from Bronze XML to Silver Parquet."
    )
    parser.add_argument("--dump-path", type=Path, default=default_dump)
    parser.add_argument("--index-path", type=Path, default=default_index)
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("data/silver/wiki_people.parquet"),
    )
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--min-chars", type=int, default=150)
    return parser.parse_args()


def main() -> None:
    """Wire real Bronze/Silver adapters into `IngestionService` and run ingestion."""
    args = parse_args()
    start_time = time.perf_counter()

    index_path = args.index_path if args.index_path.exists() else None

    # Composition Root: instantiate real adapters and inject them into the service.
    wiki_source = WikiMultistreamXmlSource(dump_path=args.dump_path, index_path=index_path)
    cleaner = MwParserWikitextCleaner()
    article_repo = ParquetArticleRepository(parquet_path=args.output_path)

    service = IngestionService(
        wiki_source=wiki_source,
        cleaner=cleaner,
        article_repo=article_repo,
    )

    console.print("[bold cyan]Starting Bronze -> Silver Ingestion (Hexagonal)[/bold cyan]")
    summary = service.run(
        limit=args.limit,
        required_titles=DEFAULT_REQUIRED_TITLES,
        min_clean_chars=args.min_chars,
    )
    elapsed = time.perf_counter() - start_time

    table = Table(title="Bronze -> Silver Ingestion Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold")
    table.add_row("Mode", "Multistream Index Seek" if index_path else "Sequential Scan")
    table.add_row("Pages scanned (Phase A)", f"{summary.scanned_pages:,}")
    table.add_row("Biographies saved (Silver)", f"{summary.saved_articles:,}")
    table.add_row("Required titles found", f"{len(summary.required_found)}/{len(DEFAULT_REQUIRED_TITLES)}")
    table.add_row("Elapsed time", f"{elapsed:.2f} s")
    console.print(table)


if __name__ == "__main__":
    main()
