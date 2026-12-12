# wiki-entity-resolution-rag

Local Data Engineering + AI Engineering project solving **Entity Resolution** by matching a simulated internal customer registry (Name + synthetic CPF + cadastral context) against Portuguese Wikipedia (`ptwiki`) biography articles using **RAG** (local vector search in DuckDB + Gemini LLM-as-a-Judge with Pydantic Structured Output).

## Architecture (Local Medallion Pipeline)

```text
[Bronze] ptwiki XML (.xml.bz2, streamed)
   │
   ▼  scripts/01_ingest_wiki_silver.py
[Silver] data/silver/wiki_people.parquet (filtered & cleaned biographies)
   │
   ▼  scripts/02_build_vectors_gold.py
[Gold]   data/gold/wiki_vectors.duckdb (contextual chunks + 384-dim E5 embeddings)
   │
   ▼  scripts/04_run_entity_resolution.py (+ data/simulated_cpf_base.csv)
[Judge]  Top-K cosine similarity + Gemini Structured Output (is_match, confidence, reasoning)
```

## Tech Stack (Zero Cost)

- **Python 3.12+** managed with [`uv`](https://docs.astral.sh/uv/)
- **Data Storage:** Parquet (`pyarrow`) + DuckDB (`array_cosine_similarity`)
- **Wikitext Parsing:** `mwparserfromhell` + stdlib `bz2` / `xml.etree.ElementTree.iterparse`
- **Local Embeddings:** `sentence-transformers` (`intfloat/multilingual-e5-small`, 384 dims)
- **LLM Judge:** Google Gemini API (`google-genai`, free tier) + `pydantic` Structured Output

## Setup

1. **Install dependencies:**
   ```bash
   uv sync
   ```
2. **Configure environment variables:**
   Copy `.env.example` to `.env` and fill in your `GEMINI_API_KEY` (and `WIKI_DUMP_PATH` if the dump is stored outside `data/bronze/`).
3. **Download the Portuguese Wikipedia dump:**
   Download `ptwiki-latest-pages-articles-multistream.xml.bz2` from [Wikimedia Dumps](https://dumps.wikimedia.org/ptwiki/latest/) and save it to:
   ```text
   data/bronze/ptwiki-latest-pages-articles-multistream.xml.bz2
   ```

## Evolution Roadmap

- **Epic 0 (Done):** Repository setup, `.gitignore`, `logbook.md`, `.agent/` rules, and dependencies.
- **Epic 1 (In Progress):** Procedural MVP ("Feijão com Arroz") scripts in `scripts/`.
- **Epic 2 (Planned):** Hexagonal / Clean Architecture refactoring (*Cosmic Python*) + unit & integration tests.
- **Epic 3 (Planned):** Hybrid search (SQL/BM25 + vector), formal evaluation metrics, structured logging, retry handling, and CLI.
