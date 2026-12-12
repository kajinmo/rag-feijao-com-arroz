"""Silver -> Gold chunking and vectorization script using local embeddings and DuckDB.

Reads cleaned Wikipedia biographies from the Silver Parquet file, splits each
article into overlapping contextual chunks (prepending the article title to
preserve entity identity), encodes them locally with `intfloat/multilingual-e5-small`,
and persists the resulting 384-dim vectors into a Gold DuckDB database.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rich.console import Console
from rich.table import Table
from sentence_transformers import SentenceTransformer

console = Console()

EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"
EMBEDDING_DIM = 384


def chunk_text_with_overlap(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[str]:
    """Split text into overlapping chunks, preferring word boundaries over mid-word cuts."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    text = text.strip()
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)

        # Se não chegamos ao final do texto, recuamos até o último espaço/quebra de linha
        # para evitar cortar uma palavra ao meio (ex: "presid" | "ente").
        if end < text_len:
            boundary = text.rfind(" ", start + chunk_size // 2, end)
            if boundary != -1:
                end = boundary

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break

        # Avançamos `start` recuando `chunk_overlap` caracteres para que o próximo chunk
        # repita um pouco do contexto do anterior (evita perder frases na fronteira).
        next_start = max(end - chunk_overlap, start + 1)
        start = next_start

    return chunks


def build_gold_vectors(
    silver_path: Path,
    gold_db_path: Path,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    max_chars_per_article: int = 8000,
    batch_size: int = 64,
) -> None:
    """Create contextual chunks, compute E5 embeddings, and store them in DuckDB."""
    if not silver_path.exists():
        raise FileNotFoundError(
            f"Silver Parquet not found at: {silver_path}\n"
            "Run scripts/01_ingest_wiki_silver.py first."
        )

    gold_db_path.parent.mkdir(parents=True, exist_ok=True)
    start_time = time.perf_counter()

    console.print("[bold cyan]Starting Silver -> Gold chunking & vectorization[/bold cyan]")
    console.print(f"  Silver Parquet: [green]{silver_path}[/green]")
    console.print(f"  Gold DuckDB:    [green]{gold_db_path}[/green]")
    console.print(
        f"  Chunking:       size=[yellow]{chunk_size}[/yellow], "
        f"overlap=[yellow]{chunk_overlap}[/yellow], "
        f"max_chars_per_article=[yellow]{max_chars_per_article or 'unlimited'}[/yellow]\n"
    )

    # 1) Lemos a tabela Silver do Parquet (em memória, pois já tem apenas ~7,5 MB).
    silver_table = pq.read_table(silver_path)
    articles = silver_table.to_pylist()

    # 2) Geramos os chunks com Contextual Chunking (injetando o título no início).
    #    Por quê? Num artigo longo (ex: Simone Tebet), um parágrafo no meio do texto
    #    pode dizer "Em 2022 ela concorreu..." sem repetir o nome. Colocar "Título: ..."
    #    em cada chunk garante que o vetor nunca perca a identidade da pessoa!
    chunk_ids: list[int] = []
    page_ids: list[int] = []
    titles: list[str] = []
    chunk_indices: list[int] = []
    chunk_texts: list[str] = []
    required_flags: list[bool] = []
    texts_for_e5: list[str] = []

    next_chunk_id = 1
    for article in articles:
        raw_text: str = article["clean_text"]
        if max_chars_per_article > 0:
            raw_text = raw_text[:max_chars_per_article]

        body_chunks = chunk_text_with_overlap(
            text=raw_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        title: str = article["title"]
        for idx, body in enumerate(body_chunks):
            contextual_text = f"Título: {title}\n\n{body}"

            chunk_ids.append(next_chunk_id)
            page_ids.append(int(article["page_id"]))
            titles.append(title)
            chunk_indices.append(idx)
            chunk_texts.append(contextual_text)
            required_flags.append(bool(article["is_required_test_case"]))

            # REGRA DE OURO da família E5 (intfloat/multilingual-e5-small):
            # Documentos/passagens DEVEM receber o prefixo "passage: " na hora de
            # gerar o embedding (e buscas na Task 1.4 receberão "query: ").
            texts_for_e5.append(f"passage: {contextual_text}")
            next_chunk_id += 1

    console.print(
        f"  Generated [bold yellow]{len(chunk_texts):,}[/bold yellow] contextual chunks "
        f"from [bold yellow]{len(articles):,}[/bold yellow] articles."
    )

    # 3) Carregamos o modelo local e geramos os embeddings em batch (custo zero!).
    console.print(f"  Loading local embedding model: [cyan]{EMBEDDING_MODEL_NAME}[/cyan] ...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    embed_start = time.perf_counter()
    embeddings: np.ndarray = model.encode(
        texts_for_e5,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    embeddings = embeddings.astype(np.float32)
    embed_elapsed = time.perf_counter() - embed_start

    if embeddings.shape != (len(chunk_texts), EMBEDDING_DIM):
        raise RuntimeError(
            f"Unexpected embeddings shape {embeddings.shape}; expected ({len(chunk_texts)}, {EMBEDDING_DIM})."
        )

    # 4) Salvamos tudo no DuckDB de uma só vez via Arrow FixedSizeListArray!
    #    Isso mapeia diretamente para o tipo nativo `FLOAT[384]` do DuckDB —
    #    que é exigido pela função `array_cosine_similarity()` na Task 1.4.
    flat_values = pa.array(embeddings.reshape(-1), type=pa.float32())
    embedding_arrow_array = pa.FixedSizeListArray.from_arrays(flat_values, EMBEDDING_DIM)

    gold_arrow_table = pa.table(
        {
            "chunk_id": pa.array(chunk_ids, type=pa.int32()),
            "page_id": pa.array(page_ids, type=pa.int64()),
            "title": pa.array(titles, type=pa.string()),
            "chunk_index": pa.array(chunk_indices, type=pa.int32()),
            "chunk_text": pa.array(chunk_texts, type=pa.string()),
            "is_required_test_case": pa.array(required_flags, type=pa.bool_()),
            "embedding": embedding_arrow_array,
        }
    )

    with duckdb.connect(str(gold_db_path)) as con:
        con.register("gold_arrow_table", gold_arrow_table)
        con.execute("CREATE OR REPLACE TABLE wiki_chunks AS SELECT * FROM gold_arrow_table")
        row_count = con.execute("SELECT COUNT(*) FROM wiki_chunks").fetchone()[0]
        col_type = con.execute(
            "SELECT data_type FROM information_schema.columns "
            "WHERE table_name = 'wiki_chunks' AND column_name = 'embedding'"
        ).fetchone()[0]

    total_elapsed = time.perf_counter() - start_time
    db_size_mb = gold_db_path.stat().st_size / (1024 * 1024)

    summary = Table(title="Task 1.2 — Silver -> Gold Summary")
    summary.add_column("Metric", style="cyan")
    summary.add_column("Value", style="bold")
    summary.add_row("Articles processed", f"{len(articles):,}")
    summary.add_row("Chunks stored in DuckDB", f"{row_count:,}")
    summary.add_row("Embedding column type", str(col_type))
    summary.add_row("Embedding time", f"{embed_elapsed:.1f} s")
    summary.add_row("Total elapsed time", f"{total_elapsed:.1f} s")
    summary.add_row("Gold DuckDB file size", f"{db_size_mb:.2f} MB")
    console.print()
    console.print(summary)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the Silver -> Gold vectorization script."""
    parser = argparse.ArgumentParser(
        description="Chunk Silver Wikipedia articles and store local E5 embeddings in DuckDB."
    )
    parser.add_argument(
        "--silver-path",
        type=Path,
        default=Path("data/silver/wiki_people.parquet"),
        help="Path to the Silver Parquet dataset.",
    )
    parser.add_argument(
        "--gold-db-path",
        type=Path,
        default=Path("data/gold/wiki_vectors.duckdb"),
        help="Destination path for the Gold DuckDB database.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=800,
        help="Target chunk size in characters.",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=150,
        help="Character overlap between consecutive chunks.",
    )
    parser.add_argument(
        "--max-chars-per-article",
        type=int,
        default=8000,
        help="Max characters to chunk per article (0 = unlimited).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for local SentenceTransformer encoding.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_gold_vectors(
        silver_path=args.silver_path,
        gold_db_path=args.gold_db_path,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        max_chars_per_article=args.max_chars_per_article,
        batch_size=args.batch_size,
    )
