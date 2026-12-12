"""Bronze -> Silver ingestion script (Approach 2: Multistream Index Seek).

Demonstrates how Wikipedia's `multistream-index.txt.bz2` enables random access
(`seek()`) to specific compressed `.bz2` blocks inside the 2.8 GB dump:
1. Phase A: Streams only the beginning of the dump to collect `LIMIT` regular
   people articles, then stops immediately.
2. Phase B: Scans the small ~28 MB index file to find exact `byte_offset`
   positions for the required test titles, seeks directly to each compressed
   block, decompresses only that 100-page block, and extracts the target page.

Compare this execution time against `scripts/01_ingest_wiki_silver.py`!
"""

from __future__ import annotations

import argparse
import bz2
import os
import re
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import mwparserfromhell
import pyarrow as pa
import pyarrow.parquet as pq
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

console = Console()

REQUIRED_TEST_TITLES: set[str] = {
    "Daniel Vorcaro",
    "Gugu Liberato",
    "Roberto Carlos",
    "Roberto Carlos (futebolista)",
    "Simone Tebet",
    "Silvio Santos",
    "Ayrton Senna",
    "Fernanda Montenegro",
}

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

NOISE_SECTION_PATTERN = re.compile(
    r"^={2,3}\s*("
    r"referências|ligações externas|ver também|bibliografia|"
    r"notas|notas e referências|fontes|leitura adicional"
    r")\s*={2,3}\s*$",
    flags=re.IGNORECASE | re.MULTILINE,
)

RESIDUAL_LINE_PATTERN = re.compile(
    r"^\s*(categoria|ficheiro|arquivo|imagem|file|image):.*$",
    flags=re.IGNORECASE | re.MULTILINE,
)
MULTIPLE_NEWLINES_PATTERN = re.compile(r"\n{3,}")
MULTIPLE_SPACES_PATTERN = re.compile(r"[ \t]{2,}")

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
    """Strip XML namespace prefix `{http://...}` from an ElementTree tag."""
    return tag.rsplit("}", 1)[-1]


def is_person_article(wikitext: str) -> bool:
    """Return True if the raw Wikitext matches Portuguese Wikipedia biography heuristics."""
    lowered = wikitext.lower()
    return any(marker in lowered for marker in PERSON_MARKERS)


def clean_wikitext(raw_wikitext: str) -> str:
    """Remove noise sections and strip Wikitext markup into plain readable prose."""
    noise_match = NOISE_SECTION_PATTERN.search(raw_wikitext)
    trimmed_text = raw_wikitext[: noise_match.start()] if noise_match else raw_wikitext

    wikicode = mwparserfromhell.parse(trimmed_text)
    plain_text = wikicode.strip_code(normalize=True, collapse=True)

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


def find_offsets_in_index(index_path: Path, target_titles: set[str]) -> dict[int, set[str]]:
    """Scan the multistream index `.txt.bz2` and map `byte_offset -> {titles}`."""
    # Cada linha do índice tem o formato: `byte_offset:page_id:titulo_do_artigo`
    # Usamos `split(":", 2)` (no máximo 2 quebras) porque alguns títulos podem conter ":"!
    offsets_to_titles: dict[int, set[str]] = defaultdict(set)
    remaining = set(target_titles)

    with bz2.open(index_path, mode="rt", encoding="utf-8") as index_file:
        for line in index_file:
            parts = line.rstrip("\n").split(":", 2)
            if len(parts) != 3:
                continue
            offset_str, _page_id, title = parts
            if title in remaining:
                offsets_to_titles[int(offset_str)].add(title)
                remaining.remove(title)
                if not remaining:
                    break

    return offsets_to_titles


def decompress_single_bz2_block(raw_dump_file, byte_offset: int) -> bytes:
    """Seek directly to `byte_offset` in the multistream dump and decompress one bz2 block."""
    # PULO DIRETO NO DISCO: o sistema operacional posiciona o ponteiro de leitura
    # direto no byte exato, sem ler nem descompactar nada do que veio antes!
    raw_dump_file.seek(byte_offset)

    # Um arquivo multistream é uma sequência de vários mini-streams `.bz2` independentes.
    # O `BZ2Decompressor` para automaticamente (`eof == True`) no fim do mini-bloco de 100 páginas!
    decompressor = bz2.BZ2Decompressor()
    chunks: list[bytes] = []

    while not decompressor.eof:
        compressed_chunk = raw_dump_file.read(65_536)  # lê em pedaços de 64 KB
        if not compressed_chunk:
            break
        chunks.append(decompressor.decompress(compressed_chunk))

    return b"".join(chunks)


def ingest_wiki_indexed(
    dump_path: Path,
    index_path: Path,
    output_path: Path,
    limit: int = 500,
    min_chars: int = 150,
) -> None:
    """Ingest `LIMIT` regular people + exact seek for required test titles."""
    if not dump_path.exists():
        raise FileNotFoundError(f"Wikipedia dump not found at: {dump_path}")
    if not index_path.exists():
        raise FileNotFoundError(f"Multistream index not found at: {index_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    total_start = time.perf_counter()

    console.print("[bold cyan]Starting Bronze -> Silver Ingestion (Approach 2: Multistream Index Seek)[/bold cyan]")
    console.print(f"  Dump:   [green]{dump_path}[/green]")
    console.print(f"  Index:  [green]{index_path}[/green]")
    console.print(f"  Output: [green]{output_path}[/green]\n")

    records: list[dict[str, object]] = []
    seen_page_ids: set[int] = set()
    found_required: set[str] = set()

    # =========================================================================
    # FASE A: Streaming rápido apenas do início do dump até completar `LIMIT`
    # =========================================================================
    phase_a_start = time.perf_counter()
    regular_count = 0
    pages_scanned = 0

    with bz2.open(dump_path, mode="rb") as bz2_stream:
        context = ET.iterparse(bz2_stream, events=("start", "end"))
        _, root = next(context)

        for event, elem in context:
            if event != "end" or _local_tag(elem.tag) != "page":
                continue

            pages_scanned += 1
            fields = extract_page_fields(elem)
            root.clear()

            if fields is None:
                continue

            page_id, title, namespace, is_redirect, wikitext = fields
            if namespace != "0" or is_redirect or not wikitext:
                continue

            is_required = title in REQUIRED_TEST_TITLES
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
            seen_page_ids.add(page_id)

            if is_required:
                found_required.add(title)
            else:
                regular_count += 1
                if regular_count >= limit:
                    break

    phase_a_elapsed = time.perf_counter() - phase_a_start
    console.print(
        f"  [green]Phase A done in {phase_a_elapsed:.2f}s:[/green] "
        f"scanned {pages_scanned:,} pages -> collected {regular_count} regular people."
    )

    # =========================================================================
    # FASE B: Busca no índice (~28 MB) + `seek()` direto nos blocos dos casos de teste
    # =========================================================================
    phase_b_start = time.perf_counter()
    missing_required = REQUIRED_TEST_TITLES - found_required

    if missing_required:
        offsets_map = find_offsets_in_index(index_path, missing_required)
        index_elapsed = time.perf_counter() - phase_b_start
        console.print(
            f"  [green]Index lookup done in {index_elapsed:.2f}s:[/green] "
            f"located {len(offsets_map)} compressed blocks for {len(missing_required)} test titles."
        )

        # Abrimos o arquivo gigante de 2,8 GB em modo binário puro para fazer `seek()`.
        with dump_path.open("rb") as raw_dump:
            for byte_offset, wanted_titles in sorted(offsets_map.items()):
                block_bytes = decompress_single_bz2_block(raw_dump, byte_offset)

                # Cada mini-bloco contém 100 tags `<page>...</page>` sem tag raiz;
                # envolvemos em `<root>...</root>` para o ElementTree fazer o parse!
                wrapped_xml = b"<root>" + block_bytes + b"</root>"
                block_root = ET.fromstring(wrapped_xml)

                for page_elem in block_root:
                    fields = extract_page_fields(page_elem)
                    if fields is None:
                        continue
                    page_id, title, namespace, is_redirect, wikitext = fields
                    if title not in wanted_titles or page_id in seen_page_ids:
                        continue
                    if namespace != "0" or is_redirect or not wikitext:
                        continue

                    clean_text = clean_wikitext(wikitext)
                    records.append(
                        {
                            "page_id": page_id,
                            "title": title,
                            "clean_text": clean_text,
                            "char_count": len(clean_text),
                            "is_required_test_case": True,
                        }
                    )
                    seen_page_ids.add(page_id)
                    found_required.add(title)
                    console.print(
                        f"    [bold green]Seeked byte {byte_offset:>13,}:[/bold green] "
                        f"{title} ({len(clean_text):,} chars)"
                    )

    phase_b_elapsed = time.perf_counter() - phase_b_start
    total_elapsed = time.perf_counter() - total_start

    # Gravamos o Parquet Silver
    table = pa.Table.from_pylist(records, schema=SILVER_SCHEMA)
    pq.write_table(table, output_path, compression="snappy")

    still_missing = REQUIRED_TEST_TITLES - found_required
    file_size_mb = output_path.stat().st_size / (1024 * 1024)

    summary = Table(title="Task 1.1 (Approach 2 — Indexed Seek) Summary")
    summary.add_column("Metric", style="cyan")
    summary.add_column("Value", style="bold")
    summary.add_row("Phase A (first 500 people)", f"{phase_a_elapsed:.2f} s ({pages_scanned:,} pages)")
    summary.add_row("Phase B (index + seek test cases)", f"{phase_b_elapsed:.2f} s")
    summary.add_row("Total elapsed time", f"{total_elapsed:.2f} s")
    summary.add_row("People saved to Silver", f"{len(records):,}")
    summary.add_row("Output Parquet size", f"{file_size_mb:.2f} MB")
    summary.add_row(
        "Missing required titles",
        "None (100% found!)" if not still_missing else ", ".join(sorted(still_missing)),
    )
    console.print()
    console.print(summary)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the indexed Bronze -> Silver ingestion script."""
    load_dotenv()
    default_dump = os.getenv(
        "WIKI_DUMP_PATH",
        "data/bronze/ptwiki-latest-pages-articles-multistream.xml.bz2",
    )
    default_index = os.getenv(
        "WIKI_INDEX_PATH",
        "data/bronze/ptwiki-latest-pages-articles-multistream-index.txt.bz2",
    )

    parser = argparse.ArgumentParser(
        description="Fast Bronze -> Silver ingestion using Wikipedia multistream index seek."
    )
    parser.add_argument("--dump-path", type=Path, default=Path(default_dump))
    parser.add_argument("--index-path", type=Path, default=Path(default_index))
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("data/silver/wiki_people_indexed.parquet"),
    )
    parser.add_argument("--limit", type=int, default=500)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ingest_wiki_indexed(
        dump_path=args.dump_path,
        index_path=args.index_path,
        output_path=args.output_path,
        limit=args.limit,
    )
