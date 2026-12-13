"""Integration tests for real local storage and parsing adapters (Parquet, DuckDB, CSV, XML, mwparser).

Run explicitly with:
    uv run pytest -m integration tests/integration/test_storage_adapters.py
"""

from __future__ import annotations

import bz2
from pathlib import Path

import pytest

from wiki_er.adapters.csv_subject_source import CsvSubjectRepository
from wiki_er.adapters.duckdb_vector_store import DuckDBVectorStore
from wiki_er.adapters.parquet_store import ParquetArticleRepository
from wiki_er.adapters.wiki_xml_source import WikiMultistreamXmlSource
from wiki_er.adapters.wikitext_cleaner import MwParserWikitextCleaner
from wiki_er.domain.models import TextChunk, WikiArticle

pytestmark = pytest.mark.integration


def test_parquet_article_repository_roundtrip(tmp_path: Path) -> None:
    parquet_path = tmp_path / "silver" / "wiki_people.parquet"
    repo = ParquetArticleRepository(parquet_path=parquet_path)

    original = [
        WikiArticle(
            page_id=101,
            title="Silvio Santos",
            clean_text="Senor Abravanel, conhecido como Silvio Santos.",
            is_required_test_case=True,
        ),
        WikiArticle(
            page_id=202,
            title="Ayrton Senna",
            clean_text="Ayrton Senna da Silva foi um piloto brasileiro.",
            is_required_test_case=False,
        ),
    ]

    repo.save(original)
    loaded = repo.load_all()

    assert parquet_path.exists()
    assert loaded == original


def test_duckdb_vector_store_save_and_cosine_search(tmp_path: Path) -> None:
    db_path = tmp_path / "gold" / "wiki_vectors.duckdb"
    store = DuckDBVectorStore(db_path=db_path, embedding_dim=4)

    chunks = [
        TextChunk(1, 10, "Silvio Santos", 0, "Título: Silvio Santos\n\nApresentador.", True),
        TextChunk(2, 20, "Ayrton Senna", 0, "Título: Ayrton Senna\n\nPiloto de F1.", True),
    ]
    embeddings = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ]

    store.save_chunks(chunks, embeddings)
    results = store.search_top_k(query_embedding=[0.95, 0.05, 0.0, 0.0], top_k=2)

    assert len(results) == 2
    assert results[0].title == "Silvio Santos"
    assert results[0].similarity > results[1].similarity


def test_duckdb_vector_store_lexical_bm25_search(tmp_path: Path) -> None:
    db_path = tmp_path / "gold" / "wiki_vectors_fts.duckdb"
    store = DuckDBVectorStore(db_path=db_path, embedding_dim=4)

    chunks = [
        TextChunk(
            1, 10, "Roberto Carlos", 0, "Roberto Carlos Braga é um cantor brasileiro.", True
        ),
        TextChunk(
            2,
            20,
            "Roberto Carlos (futebolista)",
            0,
            "Lateral esquerdo da seleção brasileira de futebol.",
            True,
        ),
        TextChunk(3, 30, "Daniel Vorcaro", 0, "Banqueiro brasileiro do Banco Master.", True),
    ]
    embeddings = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]

    store.save_chunks(chunks, embeddings)

    # Accent-insensitive Portuguese BM25 query ("selecao" matches "seleção").
    results = store.search_lexical("Roberto Carlos selecao lateral", top_k=2)

    assert len(results) == 2
    assert results[0].title == "Roberto Carlos (futebolista)"
    assert results[0].similarity > results[1].similarity

    # Blank query returns empty list without hitting DuckDB errors.
    assert store.search_lexical("   ", top_k=2) == []


def test_csv_subject_repository_reads_simulated_base() -> None:
    csv_path = Path("data/simulated_cpf_base.csv")
    if not csv_path.exists():
        pytest.skip("data/simulated_cpf_base.csv not present locally.")

    repo = CsvSubjectRepository(csv_path=csv_path)
    subjects = repo.load_all()

    assert len(subjects) == 10
    assert subjects[0].record_id == "CUST-001"
    assert subjects[0].full_name == "Daniel Vorcaro"


def test_mwparser_wikitext_cleaner_strips_real_wikitext() -> None:
    raw = (
        "{{Info/Biografia\n| nome = Ayrton Senna\n}}\n"
        "'''Ayrton Senna''' foi um [[piloto]] [[Brasil|brasileiro]] de Fórmula 1.\n\n"
        "== Referências ==\n"
        "* Fonte que deve ser removida.\n"
        "[[Categoria:Nascidos em 1960]]"
    )
    cleaner = MwParserWikitextCleaner()
    cleaned = cleaner.clean(raw)

    assert "Ayrton Senna foi um piloto brasileiro de Fórmula 1." in cleaned
    assert "Info/Biografia" not in cleaned
    assert "Fonte que deve ser removida" not in cleaned
    assert "Categoria:" not in cleaned


def test_wiki_xml_source_streams_and_seeks_real_multistream_bz2(tmp_path: Path) -> None:
    # Build two independent bz2 blocks to simulate Wikipedia's multistream format.
    block1_xml = (
        b"<mediawiki>"
        b"<page><title>Ayrton Senna</title><ns>0</ns><id>1</id>"
        b"<revision><text>Piloto brasileiro. [[Categoria:Nascidos em 1960]]</text></revision></page>"
    )
    block2_xml = (
        b"<page><title>Silvio Santos</title><ns>0</ns><id>2</id>"
        b"<revision><text>Senor Abravanel. [[Categoria:Pessoas vivas]]</text></revision></page>"
    )
    block3_xml = b"</mediawiki>"

    b1 = bz2.compress(block1_xml)
    b2 = bz2.compress(block2_xml)
    b3 = bz2.compress(block3_xml)

    dump_path = tmp_path / "mini_dump.xml.bz2"
    dump_path.write_bytes(b1 + b2 + b3)

    # Offset of block2 is len(b1)
    index_content = f"0:1:Ayrton Senna\n{len(b1)}:2:Silvio Santos\n".encode("utf-8")
    index_path = tmp_path / "mini_index.txt.bz2"
    index_path.write_bytes(bz2.compress(index_content))

    source = WikiMultistreamXmlSource(dump_path=dump_path, index_path=index_path)

    streamed = list(source.iter_pages())
    assert [p.title for p in streamed] == ["Ayrton Senna", "Silvio Santos"]

    sought = source.fetch_pages_by_titles({"Silvio Santos"})
    assert len(sought) == 1
    assert sought[0].page_id == 2
    assert "Senor Abravanel" in sought[0].wikitext
