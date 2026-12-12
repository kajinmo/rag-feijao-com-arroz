"""Entity Resolution RAG pipeline: DuckDB vector search + Gemini LLM-as-a-Judge.

For each record in `data/simulated_cpf_base.csv`:
1. Encodes the internal customer record using `intfloat/multilingual-e5-small`
   with the required `"query: "` prefix.
2. Retrieves the Top-K most similar Wikipedia biography chunks from
   `data/gold/wiki_vectors.duckdb` via `array_cosine_similarity`.
3. Sends the internal record and retrieved passages to Google Gemini with
   Pydantic Structured Output (`is_match`, `matched_title`, `confidence_score`,
   `reasoning`).
4. Prints a rich comparison table highlighting True/False Positives and Negatives.
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

import duckdb
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from rich.console import Console
from rich.table import Table
from sentence_transformers import SentenceTransformer
from tenacity import retry, stop_after_attempt, wait_exponential

console = Console()

EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


class EntityMatchVerdict(BaseModel):
    """Structured Output schema enforced on the Gemini LLM Judge."""

    is_match: bool = Field(
        description="True ONLY if the internal record and one of the Wikipedia passages clearly refer to the exact same physical person."
    )
    matched_title: str | None = Field(
        default=None,
        description="Exact Wikipedia article title from the retrieved passages when is_match is True; otherwise null.",
    )
    confidence_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence score between 0.0 and 1.0.",
    )
    reasoning: str = Field(
        description="Concise justification in Brazilian Portuguese explaining why it is or is not a match."
    )


def search_top_k_chunks(
    con: duckdb.DuckDBPyConnection,
    query_embedding: np.ndarray,
    top_k: int = 5,
) -> list[dict[str, object]]:
    """Run cosine similarity search against the Gold DuckDB vector table."""
    # O DuckDB aceita listas Python de floats convertidas via CAST(? AS FLOAT[384])
    # e calcula a similaridade de cosseno diretamente no motor analítico em C++.
    sql = """
        SELECT
            title,
            chunk_index,
            chunk_text,
            array_cosine_similarity(embedding, CAST(? AS FLOAT[384])) AS similarity
        FROM wiki_chunks
        ORDER BY similarity DESC
        LIMIT ?
    """
    rows = con.execute(sql, [query_embedding.tolist(), top_k]).fetchall()
    return [
        {
            "title": row[0],
            "chunk_index": row[1],
            "chunk_text": row[2],
            "similarity": float(row[3]),
        }
        for row in rows
    ]


def build_judge_prompt(record: dict[str, str], candidates: list[dict[str, object]]) -> str:
    """Build a strict Entity Resolution prompt for the LLM Judge."""
    formatted_passages = []
    for idx, cand in enumerate(candidates, start=1):
        formatted_passages.append(
            f"[Trecho {idx} | Artigo: \"{cand['title']}\" | Similaridade: {cand['similarity']:.3f}]\n"
            f"{cand['chunk_text']}"
        )
    passages_block = "\n\n---\n\n".join(formatted_passages)

    return f"""Você é um auditor rigoroso de Resolução de Entidades (Entity Resolution / KYC).
Sua tarefa é decidir se o REGISTRO INTERNO abaixo corresponde à MESMA PESSOA FÍSICA descrita em algum dos TRECHOS DA WIKIPEDIA recuperados.

Regras obrigatórias:
1. Só marque `is_match = true` se houver evidência consistente de que é a MESMA pessoa (ex.: nome civil/nascimento compatível, profissão, empresas, cargos, cidade ou trajetória compatíveis).
2. Cuidado extremo com HOMÔNIMOS: ter o mesmo nome NÃO basta! Se o registro interno descreve um profissional comum (ex.: dentista, analista) e a Wikipedia descreve um cantor/jogador famoso com o mesmo nome, marque `is_match = false` e `matched_title = null`.
3. Nomes civis vs. nomes artísticos SÃO válidos como match quando o artigo da Wikipedia confirma o nome de nascimento/civil ou a biografia bate claramente (ex.: Senor Abravanel -> Silvio Santos).
4. Quando `is_match = true`, preencha `matched_title` copiando EXATAMENTE o valor de `Artigo` mostrado no cabeçalho do trecho vencedor.
5. Quando `is_match = false`, `matched_title` DEVE ser `null`.

=== REGISTRO INTERNO ===
Nome completo: {record['full_name']}
Contexto cadastral: {record['context']}

=== TRECHOS DA WIKIPEDIA RECUPERADOS (TOP-K) ===
{passages_block}
"""


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=2, max=15),
    reraise=True,
)
def judge_entity_match(
    client: genai.Client,
    model_name: str,
    prompt: str,
) -> EntityMatchVerdict:
    """Call Gemini with Pydantic Structured Output and automatic retry on transient errors."""
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            # temperature=0.0 torna o julgamento o mais determinístico possível.
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=EntityMatchVerdict,
        ),
    )
    if not response.text:
        raise RuntimeError("Gemini returned an empty response.")
    return EntityMatchVerdict.model_validate_json(response.text)


def classify_outcome(expected_title: str, verdict: EntityMatchVerdict) -> tuple[str, str]:
    """Classify the judge's verdict into TP, TN, FP, FN, or WRONG_ENTITY."""
    expected_is_match = bool(expected_title.strip())

    if expected_is_match and verdict.is_match:
        if (verdict.matched_title or "").strip() == expected_title.strip():
            return "TP", "[bold green]OK (TP)[/bold green]"
        return "WRONG_ENTITY", "[bold red]WRONG ENTITY[/bold red]"

    if not expected_is_match and not verdict.is_match:
        return "TN", "[bold green]OK (TN)[/bold green]"

    if not expected_is_match and verdict.is_match:
        return "FP", "[bold white on red] FALSE POSITIVE [/bold white on red]"

    return "FN", "[bold yellow]FALSE NEGATIVE[/bold yellow]"


def run_entity_resolution(
    csv_path: Path,
    gold_db_path: Path,
    model_name: str = DEFAULT_GEMINI_MODEL,
    top_k: int = 5,
    request_delay: float = 1.5,
) -> None:
    """Run end-to-end RAG Entity Resolution over the simulated internal base."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY not found in environment. Please configure your .env file."
        )

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Simulated CPF base not found at: {csv_path}\n"
            "Run scripts/03_generate_cpf_base.py first."
        )
    if not gold_db_path.exists():
        raise FileNotFoundError(
            f"Gold DuckDB not found at: {gold_db_path}\n"
            "Run scripts/02_build_vectors_gold.py first."
        )

    with csv_path.open("r", encoding="utf-8") as f:
        records = list(csv.DictReader(f))

    console.print("[bold cyan]Starting Task 1.4 — RAG + Gemini Judge Entity Resolution[/bold cyan]")
    console.print(f"  Records to evaluate: [yellow]{len(records)}[/yellow]")
    console.print(f"  Embedding model:     [cyan]{EMBEDDING_MODEL_NAME}[/cyan]")
    console.print(f"  LLM Judge model:     [cyan]{model_name}[/cyan] (Top-K={top_k})\n")

    # Tentamos carregar do cache local primeiro (instantâneo e sem bater no Hugging Face).
    try:
        embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME, local_files_only=True)
    except Exception:
        embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    genai_client = genai.Client(api_key=api_key)

    results: list[dict[str, object]] = []
    counts = {"TP": 0, "TN": 0, "FP": 0, "FN": 0, "WRONG_ENTITY": 0}

    with duckdb.connect(str(gold_db_path), read_only=True) as con:
        for idx, record in enumerate(records, start=1):
            # REGRA DE OURO DO E5: na consulta, usamos sempre o prefixo "query: "!
            query_text = f"query: {record['full_name']}. {record['context']}"
            query_vector = embed_model.encode(
                query_text,
                normalize_embeddings=True,
                convert_to_numpy=True,
            ).astype(np.float32)

            candidates = search_top_k_chunks(con, query_vector, top_k=top_k)
            prompt = build_judge_prompt(record, candidates)

            console.print(
                f"  [{idx}/{len(records)}] Judging [bold]{record['full_name']}[/bold] "
                f"(top retrieval: {candidates[0]['title']} @ {candidates[0]['similarity']:.3f})..."
            )
            verdict = judge_entity_match(genai_client, model_name, prompt)

            outcome_code, outcome_label = classify_outcome(record["expected_wiki_title"], verdict)
            counts[outcome_code] += 1

            results.append(
                {
                    "record": record,
                    "top_candidate": candidates[0]["title"],
                    "top_similarity": candidates[0]["similarity"],
                    "verdict": verdict,
                    "outcome_label": outcome_label,
                }
            )

            # Pausa curta entre chamadas para respeitar o rate limit gratuito do Gemini.
            if idx < len(records) and request_delay > 0:
                time.sleep(request_delay)

    # Tabela comparativa final (Esperado vs. Obtido)
    table = Table(title="Task 1.4 — Entity Resolution Evaluation (Expected vs. Obtained)")
    table.add_column("ID", style="cyan")
    table.add_column("Internal Name", style="bold")
    table.add_column("Expected", style="green")
    table.add_column("Obtained (Judge)", style="magenta")
    table.add_column("Conf.", justify="right")
    table.add_column("Status")

    for item in results:
        rec = item["record"]
        verdict: EntityMatchVerdict = item["verdict"]
        expected_disp = rec["expected_wiki_title"] or "(NO MATCH)"
        obtained_disp = verdict.matched_title if verdict.is_match else "(NO MATCH)"

        table.add_row(
            rec["record_id"],
            rec["full_name"],
            expected_disp,
            obtained_disp or "(NO MATCH)",
            f"{verdict.confidence_score:.2f}",
            item["outcome_label"],
        )

    console.print()
    console.print(table)

    console.print("\n[bold cyan]Judge Reasoning Details:[/bold cyan]")
    for item in results:
        rec = item["record"]
        verdict = item["verdict"]
        console.print(
            f"  [bold]{rec['record_id']} ({rec['full_name']})[/bold] -> "
            f"{item['outcome_label']} | [dim]{verdict.reasoning}[/dim]"
        )

    correct = counts["TP"] + counts["TN"]
    total = len(results)
    console.print(
        f"\n[bold]Summary:[/bold] {correct}/{total} correct "
        f"(TP={counts['TP']}, TN={counts['TN']}, "
        f"[bold red]FP={counts['FP']}[/bold red], "
        f"FN={counts['FN']}, WRONG_ENTITY={counts['WRONG_ENTITY']})"
    )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the Entity Resolution evaluation script."""
    parser = argparse.ArgumentParser(
        description="Run RAG vector retrieval + Gemini LLM-as-a-Judge Entity Resolution."
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=Path("data/simulated_cpf_base.csv"),
        help="Path to the simulated internal CPF CSV.",
    )
    parser.add_argument(
        "--gold-db-path",
        type=Path,
        default=Path("data/gold/wiki_vectors.duckdb"),
        help="Path to the Gold DuckDB vector database.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_GEMINI_MODEL,
        help="Gemini model name for the LLM Judge.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top chunks to retrieve from DuckDB per record.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.5,
        help="Delay in seconds between Gemini API calls to avoid free-tier rate limits.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_entity_resolution(
        csv_path=args.csv_path,
        gold_db_path=args.gold_db_path,
        model_name=args.model,
        top_k=args.top_k,
        request_delay=args.delay,
    )
