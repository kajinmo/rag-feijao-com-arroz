"""Composition Root (CLI entrypoint) for RAG Entity Resolution with Gemini Judge."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from wiki_er.adapters.csv_subject_source import CsvSubjectRepository
from wiki_er.adapters.duckdb_vector_store import DuckDBVectorStore
from wiki_er.adapters.e5_embedder import DEFAULT_E5_DIM, DEFAULT_E5_MODEL_NAME, E5LocalEmbedder
from wiki_er.adapters.gemini_judge import DEFAULT_GEMINI_MODEL, GeminiEntityJudge
from wiki_er.domain.models import MatchOutcome
from wiki_er.services.resolution_service import ResolutionService

console = Console()

# Presentation-layer badges (kept strictly out of `domain/evaluation.py`).
OUTCOME_STYLES: dict[MatchOutcome, str] = {
    MatchOutcome.TP: "[bold green]OK (TP)[/bold green]",
    MatchOutcome.TN: "[bold green]OK (TN)[/bold green]",
    MatchOutcome.FP: "[bold white on red] FALSE POSITIVE [/bold white on red]",
    MatchOutcome.FN: "[bold yellow]FALSE NEGATIVE[/bold yellow]",
    MatchOutcome.WRONG_ENTITY: "[bold red]WRONG ENTITY[/bold red]",
}


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the Entity Resolution entrypoint."""
    parser = argparse.ArgumentParser(
        description="Run RAG Entity Resolution (DuckDB Top-K + Gemini Judge)."
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=Path("data/simulated_cpf_base.csv"),
    )
    parser.add_argument(
        "--gold-db-path",
        type=Path,
        default=Path("data/gold/wiki_vectors.duckdb"),
    )
    parser.add_argument("--model", type=str, default=DEFAULT_GEMINI_MODEL)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--delay", type=float, default=1.5)
    return parser.parse_args()


def main() -> None:
    """Load credentials, wire real adapters into `ResolutionService`, and print results."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY not found in environment. Please configure your .env file."
        )

    args = parse_args()
    start_time = time.perf_counter()

    # Composition Root: instantiate real adapters and inject them into the service.
    subject_repo = CsvSubjectRepository(csv_path=args.csv_path)
    embedder = E5LocalEmbedder(model_name=DEFAULT_E5_MODEL_NAME)
    vector_store = DuckDBVectorStore(
        db_path=args.gold_db_path,
        embedding_dim=DEFAULT_E5_DIM,
    )
    judge = GeminiEntityJudge(
        api_key=api_key,
        model_name=args.model,
        request_delay_seconds=args.delay,
    )

    service = ResolutionService(
        subject_repo=subject_repo,
        embedder=embedder,
        vector_store=vector_store,
        judge=judge,
    )

    console.print("[bold cyan]Starting Entity Resolution RAG Pipeline (Hexagonal)[/bold cyan]")
    results = service.resolve_all(top_k=args.top_k)
    elapsed = time.perf_counter() - start_time

    table = Table(title="Entity Resolution Results")
    table.add_column("ID", style="cyan")
    table.add_column("Subject Name")
    table.add_column("Expected")
    table.add_column("Predicted")
    table.add_column("Conf.")
    table.add_column("Outcome")

    correct_count = 0
    for res in results:
        if res.outcome in (MatchOutcome.TP, MatchOutcome.TN):
            correct_count += 1
        table.add_row(
            res.subject.record_id,
            res.subject.full_name,
            res.subject.expected_wiki_title or "(none)",
            res.verdict.matched_title or "(none)",
            f"{res.verdict.confidence_score:.2f}",
            OUTCOME_STYLES[res.outcome],
        )

    console.print(table)
    console.print(
        f"\n[bold]Accuracy:[/bold] {correct_count}/{len(results)} | "
        f"[bold]Elapsed:[/bold] {elapsed:.2f} s"
    )


if __name__ == "__main__":
    main()
