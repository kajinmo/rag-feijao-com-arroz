"""Unified CLI Composition Root (`wiki-er`) exposing `ingest`, `index`, and `resolve`."""

from __future__ import annotations

import argparse
import os
import time
from collections.abc import Sequence
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from wiki_er.adapters.csv_subject_source import CsvSubjectRepository
from wiki_er.adapters.duckdb_vector_store import DuckDBVectorStore
from wiki_er.adapters.e5_embedder import DEFAULT_E5_DIM, DEFAULT_E5_MODEL_NAME, E5LocalEmbedder
from wiki_er.adapters.gemini_judge import DEFAULT_GEMINI_MODEL, GeminiEntityJudge
from wiki_er.adapters.parquet_store import ParquetArticleRepository
from wiki_er.adapters.report_exporter import FileReportExporter
from wiki_er.adapters.wiki_xml_source import WikiMultistreamXmlSource
from wiki_er.adapters.wikitext_cleaner import MwParserWikitextCleaner
from wiki_er.domain.evaluation import compute_metrics
from wiki_er.domain.models import SearchMode
from wiki_er.entrypoints.ingest_silver import DEFAULT_REQUIRED_TITLES
from wiki_er.entrypoints.resolve_entities import OUTCOME_STYLES
from wiki_er.logging_config import configure_logging
from wiki_er.services.indexing_service import IndexingService
from wiki_er.services.ingestion_service import IngestionService
from wiki_er.services.resolution_service import ResolutionService

console = Console()


def build_parser() -> argparse.ArgumentParser:
    """Build the unified `wiki-er` CLI argument parser with subcommands."""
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
        prog="wiki-er",
        description="Local RAG Entity Resolution pipeline over Portuguese Wikipedia (Medallion + Hexagonal).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO).",
    )
    parser.add_argument(
        "--log-format",
        default="text",
        choices=["text", "json"],
        help="Logging output format: human-readable 'text' or structured 'json' (default: text).",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- Subcommand 1: ingest (Bronze -> Silver) ---
    ingest_parser = subparsers.add_parser(
        "ingest",
        help="Ingest Portuguese Wikipedia biographies from Bronze XML to Silver Parquet.",
    )
    ingest_parser.add_argument("--dump-path", type=Path, default=default_dump)
    ingest_parser.add_argument("--index-path", type=Path, default=default_index)
    ingest_parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("data/silver/wiki_people.parquet"),
    )
    ingest_parser.add_argument("--limit", type=int, default=500)
    ingest_parser.add_argument("--min-chars", type=int, default=150)

    # --- Subcommand 2: index (Silver -> Gold) ---
    index_parser = subparsers.add_parser(
        "index",
        help="Chunk Silver biographies, compute local E5 embeddings, and build Gold DuckDB + BM25 index.",
    )
    index_parser.add_argument(
        "--silver-path",
        type=Path,
        default=Path("data/silver/wiki_people.parquet"),
    )
    index_parser.add_argument(
        "--gold-db-path",
        type=Path,
        default=Path("data/gold/wiki_vectors.duckdb"),
    )
    index_parser.add_argument("--chunk-size", type=int, default=800)
    index_parser.add_argument("--chunk-overlap", type=int, default=150)
    index_parser.add_argument("--max-chars", type=int, default=8000)
    index_parser.add_argument("--batch-size", type=int, default=64)

    # --- Subcommand 3: resolve (RAG + Gemini Judge + Formal Metrics) ---
    resolve_parser = subparsers.add_parser(
        "resolve",
        help="Run RAG Entity Resolution (vector or hybrid RRF + Gemini Judge) and compute formal metrics.",
    )
    resolve_parser.add_argument(
        "--csv-path",
        type=Path,
        default=Path("data/simulated_cpf_base.csv"),
    )
    resolve_parser.add_argument(
        "--gold-db-path",
        type=Path,
        default=Path("data/gold/wiki_vectors.duckdb"),
    )
    resolve_parser.add_argument("--model", type=str, default=DEFAULT_GEMINI_MODEL)
    resolve_parser.add_argument("--top-k", type=int, default=5)
    resolve_parser.add_argument(
        "--search-mode",
        type=str,
        default=SearchMode.HYBRID.value,
        choices=[mode.value for mode in SearchMode],
        help="Retrieval strategy: 'hybrid' (vector + BM25 via RRF) or 'vector' (default: hybrid).",
    )
    resolve_parser.add_argument("--delay", type=float, default=1.5)
    resolve_parser.add_argument("--max-retries", type=int, default=3)
    resolve_parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Optional path to export a machine-readable JSON evaluation report.",
    )
    resolve_parser.add_argument(
        "--report-md",
        type=Path,
        default=None,
        help="Optional path to export a human-readable Markdown evaluation report.",
    )

    return parser


def _run_ingest(args: argparse.Namespace) -> None:
    """Wire Bronze/Silver adapters into `IngestionService` and print summary."""
    start_time = time.perf_counter()
    index_path = args.index_path if args.index_path.exists() else None

    service = IngestionService(
        wiki_source=WikiMultistreamXmlSource(dump_path=args.dump_path, index_path=index_path),
        cleaner=MwParserWikitextCleaner(),
        article_repo=ParquetArticleRepository(parquet_path=args.output_path),
    )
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
    table.add_row(
        "Required titles found",
        f"{len(summary.required_found)}/{len(DEFAULT_REQUIRED_TITLES)}",
    )
    table.add_row("Elapsed time", f"{elapsed:.2f} s")
    console.print(table)


def _run_index(args: argparse.Namespace) -> None:
    """Wire Silver/Gold adapters into `IndexingService` and print summary."""
    start_time = time.perf_counter()
    service = IndexingService(
        article_repo=ParquetArticleRepository(parquet_path=args.silver_path),
        embedder=E5LocalEmbedder(
            model_name=DEFAULT_E5_MODEL_NAME,
            batch_size=args.batch_size,
            show_progress_bar=True,
        ),
        vector_store=DuckDBVectorStore(
            db_path=args.gold_db_path,
            embedding_dim=DEFAULT_E5_DIM,
        ),
    )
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
    table.add_row("Chunks indexed (Vector + BM25)", f"{summary.chunks_indexed:,}")
    table.add_row("Gold DB path", str(args.gold_db_path))
    table.add_row("Elapsed time", f"{elapsed:.2f} s")
    console.print(table)


def _run_resolve(args: argparse.Namespace) -> None:
    """Wire Resolution adapters, run evaluation, print formal metrics, and export reports."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY not found in environment. Please configure your .env file."
        )

    search_mode = SearchMode(args.search_mode)
    start_time = time.perf_counter()

    service = ResolutionService(
        subject_repo=CsvSubjectRepository(csv_path=args.csv_path),
        embedder=E5LocalEmbedder(model_name=DEFAULT_E5_MODEL_NAME),
        vector_store=DuckDBVectorStore(
            db_path=args.gold_db_path,
            embedding_dim=DEFAULT_E5_DIM,
        ),
        judge=GeminiEntityJudge(
            api_key=api_key,
            model_name=args.model,
            request_delay_seconds=args.delay,
            max_retries=args.max_retries,
        ),
    )

    results = service.resolve_all(top_k=args.top_k, search_mode=search_mode)
    metrics = compute_metrics(results)
    elapsed = time.perf_counter() - start_time

    results_table = Table(title=f"Entity Resolution Results ({search_mode.value.upper()})")
    results_table.add_column("ID", style="cyan")
    results_table.add_column("Subject Name")
    results_table.add_column("Expected")
    results_table.add_column("Predicted")
    results_table.add_column("Conf.")
    results_table.add_column("Outcome")

    for res in results:
        results_table.add_row(
            res.subject.record_id,
            res.subject.full_name,
            res.subject.expected_wiki_title or "(none)",
            res.verdict.matched_title or "(none)",
            f"{res.verdict.confidence_score:.2f}",
            OUTCOME_STYLES[res.outcome],
        )
    console.print(results_table)

    metrics_table = Table(title="Formal Evaluation Metrics")
    metrics_table.add_column("Metric", style="cyan")
    metrics_table.add_column("Value", style="bold")
    metrics_table.add_row("Counts", f"TP={metrics.tp} | TN={metrics.tn} | FP={metrics.fp} | FN={metrics.fn} | WRONG={metrics.wrong_entity}")
    metrics_table.add_row("Accuracy", f"{metrics.accuracy:.2%}")
    metrics_table.add_row("Precision", f"{metrics.precision:.2%}")
    metrics_table.add_row("Recall", f"{metrics.recall:.2%}")
    metrics_table.add_row("F1-Score", f"{metrics.f1_score:.2%}")
    metrics_table.add_row("False Positive Rate (FPR)", f"{metrics.fpr:.2%}")
    metrics_table.add_row("Elapsed time", f"{elapsed:.2f} s")
    console.print(metrics_table)

    if args.report_json or args.report_md:
        exporter = FileReportExporter()
        metadata: dict[str, object] = {
            "search_mode": search_mode.value,
            "model": args.model,
            "top_k": args.top_k,
            "elapsed_seconds": round(elapsed, 2),
        }
        if args.report_json:
            saved = exporter.export_json(results, metrics, args.report_json, metadata=metadata)
            console.print(f"[green]JSON report saved to:[/green] {saved}")
        if args.report_md:
            saved = exporter.export_markdown(results, metrics, args.report_md, metadata=metadata)
            console.print(f"[green]Markdown report saved to:[/green] {saved}")


def main(argv: Sequence[str] | None = None) -> None:
    """Parse CLI arguments, configure structured logging, and dispatch subcommands."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(level=args.log_level, log_format=args.log_format)

    if args.command == "ingest":
        _run_ingest(args)
    elif args.command == "index":
        _run_index(args)
    elif args.command == "resolve":
        _run_resolve(args)


if __name__ == "__main__":
    main()
