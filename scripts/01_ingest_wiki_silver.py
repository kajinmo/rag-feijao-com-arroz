"""Bronze -> Silver ingestion script for Portuguese Wikipedia biographies.

Streams the compressed multistream XML dump (`.xml.bz2`) without loading the
file into memory, filters for people articles using category/infobox heuristics,
cleans Wikitext markup, and writes the result to a Silver Parquet dataset.
"""

from __future__ import annotations

import argparse
import bz2
import os
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mwparserfromhell
import pyarrow as pa
import pyarrow.parquet as pq
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

console = Console()

# Lista de títulos obrigatórios que correspondem aos casos positivos da nossa
# base interna simulada (Task 1.3). Garantimos que eles entrem no Parquet Silver
# mesmo quando usamos um LIMIT baixo (ex: 500 pessoas) para rodar rápido.
REQUIRED_TEST_TITLES: set[str] = {
    "Daniel Vorcaro",
    "Gugu Liberato",
    "Roberto Carlos",
    "Roberto Carlos (futebolista)",
    "Simone Tebet",
    "Luiza Helena Trajano",
    "Silvio Santos",
    "Ayrton Senna",
    "Fernanda Montenegro",
}

# Padrões de categoria e infobox que indicam fortemente que um artigo da ptwiki
# é a biografia de uma pessoa (e não uma cidade, empresa, filme ou evento).
PERSON_MARKERS: tuple[str, ...] = (
    "[[categoria:nascidos em ",
    "[[categoria:pessoas vivas]]",
    "[[categoria:mortos em ",
    "{{info/biografia",
    "{{info/político",
    "{{info/futebolista",
    "{{info/música/artista",
    "{{info/ator",
    "{{info/desportista",
    "{{info/automobilista",
    "{{info/empresário",
)

# Regex que identifica o início de seções de ruído no final dos artigos da
# Wikipedia. Tudo a partir do primeiro cabeçalho encontrado é descartado para
# não poluir os chunks e os embeddings com links e citações bibliográficas.
NOISE_SECTION_PATTERN = re.compile(
    r"^={2,3}\s*("
    r"referências|ligações externas|ver também|bibliografia|"
    r"notas|notas e referências|fontes|leitura adicional"
    r")\s*={2,3}\s*$",
    flags=re.IGNORECASE | re.MULTILINE,
)

# Regex auxiliar para remover linhas residuais de arquivos/imagens e categorias
# que às vezes sobram após o strip_code() do mwparserfromhell.
RESIDUAL_LINE_PATTERN = re.compile(
    r"^\s*(categoria|ficheiro|arquivo|imagem|file|image):.*$",
    flags=re.IGNORECASE | re.MULTILINE,
)
MULTIPLE_NEWLINES_PATTERN = re.compile(r"\n{3,}")
MULTIPLE_SPACES_PATTERN = re.compile(r"[ \t]{2,}")

# Schema explícito do Parquet Silver: definir tipos explicitamente evita
# surpresas de inferência automática e documenta o contrato de dados.
SILVER_SCHEMA = pa.schema(
    [
        ("page_id", pa.int64()),
        ("title", pa.string()),
        ("clean_text", pa.string()),
        ("char_count", pa.int32()),
        ("is_required_test_case", pa.bool_()),
    ]
)


def _local_tag(tag: str) -> str:
    """Strip the XML namespace prefix `{http://...}` from an ElementTree tag."""
    # No XML da Wikipedia, cada tag vem como "{http://www.mediawiki.org/...}page".
    # Cortando no último "}", pegamos apenas "page", "title", "ns", "text", etc.
    return tag.rsplit("}", 1)[-1]


def is_person_article(wikitext: str) -> bool:
    """Return True if the raw Wikitext matches Portuguese Wikipedia biography heuristics."""
    lowered = wikitext.lower()
    return any(marker in lowered for marker in PERSON_MARKERS)


def clean_wikitext(raw_wikitext: str) -> str:
    """Remove noise sections and strip Wikitext markup into plain readable prose."""
    # 1) Cortamos o artigo antes das seções de ruído (Referências, Ligações externas...)
    #    Isso economiza tempo de parsing e evita lixo nos vetores do RAG.
    noise_match = NOISE_SECTION_PATTERN.search(raw_wikitext)
    trimmed_text = raw_wikitext[: noise_match.start()] if noise_match else raw_wikitext

    # 2) Usamos mwparserfromhell para converter Wikitext em texto limpo,
    #    removendo infoboxes {{...}}, tabelas e marcações de link [[A|B]] -> B.
    wikicode = mwparserfromhell.parse(trimmed_text)
    plain_text = wikicode.strip_code(normalize=True, collapse=True)

    # 3) Pós-limpeza leve para remover linhas residuais de Categoria/Ficheiro
    #    e normalizar espaços e quebras de linha excessivas.
    plain_text = RESIDUAL_LINE_PATTERN.sub("", plain_text)
    plain_text = MULTIPLE_SPACES_PATTERN.sub(" ", plain_text)
    plain_text = MULTIPLE_NEWLINES_PATTERN.sub("\n\n", plain_text)
    return plain_text.strip()


def extract_page_fields(page_elem: ET.Element) -> tuple[int, str, str, bool, str] | None:
    """Extract (page_id, title, namespace, is_redirect, wikitext) from a `<page>` element."""
    page_id_str: str | None = None
    title: str | None = None
    namespace: str | None = None
    is_redirect = False
    wikitext = ""

    for child in page_elem:
        tag = _local_tag(child.tag)
        if tag == "id" and page_id_str is None:
            page_id_str = child.text
        elif tag == "title":
            title = child.text
        elif tag == "ns":
            namespace = child.text
        elif tag == "redirect":
            is_redirect = True
        elif tag == "revision":
            for rev_child in child:
                if _local_tag(rev_child.tag) == "text" and rev_child.text:
                    wikitext = rev_child.text
                    break

    if not page_id_str or not title or namespace is None:
        return None

    return int(page_id_str), title, namespace, is_redirect, wikitext


def ingest_wiki_to_silver(
    dump_path: Path,
    output_path: Path,
    limit: int = 500,
    min_chars: int = 150,
    scan_for_required: bool = True,
) -> None:
    """Stream the Wikipedia `.xml.bz2` dump and save cleaned biographies to Parquet."""
    if not dump_path.exists():
        raise FileNotFoundError(
            f"Wikipedia dump not found at: {dump_path}\n"
            "Download it from https://dumps.wikimedia.org/ptwiki/latest/ "
            "or set WIKI_DUMP_PATH in your .env file."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Controlamos dois conjuntos:
    # - `regular_count`: pessoas "comuns" coletadas até bater o LIMIT (ex: 500)
    # - `remaining_required`: títulos obrigatórios de teste que ainda faltam achar
    remaining_required: set[str] = set(REQUIRED_TEST_TITLES) if scan_for_required else set()
    records: list[dict[str, object]] = []
    regular_count = 0
    pages_scanned = 0
    start_time = time.perf_counter()

    console.print(f"[bold cyan]Starting Bronze -> Silver streaming ingestion[/bold cyan]")
    console.print(f"  Dump:   [green]{dump_path}[/green]")
    console.print(f"  Output: [green]{output_path}[/green]")
    console.print(f"  Limit:  [yellow]{limit}[/yellow] regular people + [yellow]{len(remaining_required)}[/yellow] required test titles\n")

    # bz2.open() abre o arquivo compactado como um stream binário contínuo.
    # O Python descompacta pequenos blocos sob demanda sem extrair 10 GB no disco.
    with bz2.open(dump_path, mode="rb") as bz2_stream:
        # iterparse lê o XML incrementalmente, emitindo eventos "start" e "end".
        context = ET.iterparse(bz2_stream, events=("start", "end"))

        # Capturamos o elemento raiz (<mediawiki>) no primeiro evento "start".
        # Vamos chamar `root.clear()` após cada <page> para manter a RAM constante!
        _, root = next(context)

        for event, elem in context:
            if event != "end" or _local_tag(elem.tag) != "page":
                continue

            pages_scanned += 1
            if pages_scanned % 25_000 == 0:
                elapsed = time.perf_counter() - start_time
                console.print(
                    f"  [dim]Scanned {pages_scanned:,} pages ({elapsed:.1f}s) | "
                    f"Regular: {regular_count}/{limit} | "
                    f"Required found: {len(REQUIRED_TEST_TITLES) - len(remaining_required)}/{len(REQUIRED_TEST_TITLES)}[/dim]"
                )

            fields = extract_page_fields(elem)
            # Liberamos a memória deste <page> imediatamente antes de qualquer `continue`.
            root.clear()

            if fields is None:
                continue

            page_id, title, namespace, is_redirect, wikitext = fields

            # Namespace "0" = artigo enciclopédico real (ignora Discussão, Ajuda, Categoria, etc.).
            # Também ignoramos páginas de redirecionamento (#REDIRECIONAMENTO).
            if namespace != "0" or is_redirect or not wikitext:
                continue

            is_required = title in remaining_required

            # Pulo do gato do Jeito 1:
            # Depois de bater o `limit` de pessoas comuns, pulamos TUDO rapidamente
            # sem rodar heurística nem limpeza de texto — só olhamos se o título
            # está na nossa lista de casos obrigatórios que ainda faltam!
            if regular_count >= limit and not is_required:
                continue

            if not is_required and not is_person_article(wikitext):
                continue

            clean_text = clean_wikitext(wikitext)
            if len(clean_text) < min_chars:
                continue

            records.append(
                {
                    "page_id": page_id,
                    "title": title,
                    "clean_text": clean_text,
                    "char_count": len(clean_text),
                    "is_required_test_case": is_required,
                }
            )

            if is_required:
                remaining_required.remove(title)
                console.print(f"  [bold green]Found required test title:[/bold green] {title} ({len(clean_text):,} chars)")
            else:
                regular_count += 1

            # Condição de parada: já temos todas as pessoas comuns E todos os casos de teste!
            if regular_count >= limit and not remaining_required:
                console.print("\n[bold green]Reached LIMIT and found all required test titles. Stopping stream early![/bold green]")
                break

    elapsed_total = time.perf_counter() - start_time

    # Convertemos a lista de dicionários para uma Tabela Arrow tipada e salvamos em Parquet.
    # Parquet é colunar e comprimido (Snappy por padrão) — super rápido para ler no DuckDB depois!
    table = pa.Table.from_pylist(records, schema=SILVER_SCHEMA)
    pq.write_table(table, output_path, compression="snappy")

    _print_summary(
        output_path=output_path,
        pages_scanned=pages_scanned,
        total_saved=len(records),
        remaining_required=remaining_required,
        elapsed_seconds=elapsed_total,
    )


def _print_summary(
    output_path: Path,
    pages_scanned: int,
    total_saved: int,
    remaining_required: set[str],
    elapsed_seconds: float,
) -> None:
    """Display a clean execution summary in the terminal."""
    file_size_mb = output_path.stat().st_size / (1024 * 1024)

    summary_table = Table(title="Task 1.1 — Bronze -> Silver Summary")
    summary_table.add_column("Metric", style="cyan")
    summary_table.add_column("Value", style="bold")
    summary_table.add_row("Pages scanned", f"{pages_scanned:,}")
    summary_table.add_row("People saved to Silver", f"{total_saved:,}")
    summary_table.add_row("Output Parquet size", f"{file_size_mb:.2f} MB")
    summary_table.add_row("Total elapsed time", f"{elapsed_seconds:.1f} s")
    summary_table.add_row(
        "Missing required titles",
        "None (100% found!)" if not remaining_required else ", ".join(sorted(remaining_required)),
    )
    console.print()
    console.print(summary_table)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the Bronze -> Silver ingestion script."""
    load_dotenv()
    default_dump = os.getenv(
        "WIKI_DUMP_PATH",
        "data/bronze/ptwiki-latest-pages-articles-multistream.xml.bz2",
    )

    parser = argparse.ArgumentParser(
        description="Stream Portuguese Wikipedia XML dump and extract cleaned people biographies to Parquet."
    )
    parser.add_argument(
        "--dump-path",
        type=Path,
        default=Path(default_dump),
        help="Path to ptwiki-latest-pages-articles-multistream.xml.bz2",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("data/silver/wiki_people.parquet"),
        help="Destination path for the Silver Parquet file.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=500,
        help="Number of regular people articles to collect (in addition to required test titles).",
    )
    parser.add_argument(
        "--no-required-scan",
        action="store_true",
        help="Stop immediately after reaching --limit without scanning the rest of the dump for required test titles.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ingest_wiki_to_silver(
        dump_path=args.dump_path,
        output_path=args.output_path,
        limit=args.limit,
        scan_for_required=not args.no_required_scan,
    )
