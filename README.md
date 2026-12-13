# wiki-entity-resolution-rag

Local Data Engineering + AI Engineering project solving **Entity Resolution** by matching a simulated internal customer registry (Name + synthetic CPF + cadastral context) against Portuguese Wikipedia (`ptwiki`) biography articles using **RAG** (local vector search in DuckDB + Gemini LLM-as-a-Judge with Pydantic Structured Output).

## Architecture

### 1. Data Flow (Local Medallion Pipeline)

```text
[Bronze] ptwiki XML (.xml.bz2 + multistream-index.txt.bz2)
   │
   ▼  Ingestion (streaming bz2 + multistream byte-offset seek)
[Silver] data/silver/wiki_people.parquet (508 cleaned biographies, 7.47 MB)
   │
   ▼  Chunking & Vectorization (contextual chunks + E5 embeddings)
[Gold]   data/gold/wiki_vectors.duckdb (5,196 chunks + FLOAT[384] vectors, 9.26 MB)
   │
   ▼  Entity Resolution (Top-5 cosine similarity + Gemini Structured Output)
[Judge]  Typed verdict: is_match, matched_title, confidence_score, reasoning
```

### 2. Software Architecture (Hexagonal / *Cosmic Python* — Epic 2)

To keep business rules testable and independent from databases, file formats, and LLM providers, the codebase is being refactored from procedural scripts (`scripts/`) into a Hexagonal Architecture under `src/wiki_er/`:

```text
entrypoints/  ──▶  adapters/  ──▶  ports/  ◀──  services/  ──▶  domain/
(CLI / wiring)     (DuckDB, E5,    (typing.     (Use cases,     (Pure models,
                    Gemini, XML,    Protocol     orchestration   chunking,
                    Parquet, CSV)   contracts)   via DI)         heuristics)
```

- **`domain/`**: Pure Python models (`WikiArticle`, `TextChunk`, `SubjectRecord`, `RetrievedChunk`, `EntityVerdict`) and business rules (`wiki_rules`, overlapping contextual `chunking`, judge `prompts`, and verdict `evaluation`). Zero external infrastructure imports.
- **`ports/`**: Structural interfaces (`typing.Protocol`) defining what services need from external systems (`WikiSourcePort`, `ArticleRepositoryPort`, `EmbedderPort`, `VectorStorePort`, `EntityJudgePort`, `SubjectRepositoryPort`).
- **`services/`**: Application use cases (`IngestionService`, `IndexingService`, `ResolutionService`) that depend strictly on `domain/` and `ports/` via **Dependency Injection**.
- **`adapters/`**: Concrete implementations of each port (Multistream XML reader, `mwparserfromhell` cleaner, PyArrow Parquet, `intfloat/multilingual-e5-small`, DuckDB vector store, Google Gemini judge, CSV reader).
- **`entrypoints/`**: Composition roots that wire real adapters into services and expose runnable pipeline commands.

## Tech Stack (Zero Cost)

- **Python 3.12+** managed with [`uv`](https://docs.astral.sh/uv/)
- **Data Storage:** Parquet (`pyarrow`) + DuckDB (`array_cosine_similarity`)
- **Wikitext Parsing:** `mwparserfromhell` + stdlib `bz2` / `xml.etree.ElementTree.iterparse`
- **Local Embeddings:** `sentence-transformers` (`intfloat/multilingual-e5-small`, 384 dims)
- **LLM Judge:** Google Gemini API (`google-genai`, free tier) + `pydantic` Structured Output
- **Testing:** `pytest` (two-gear suite: fast in-memory unit tests + opt-in integration tests)

## Setup

1. **Install dependencies:**
   ```bash
   uv sync
   ```
2. **Configure environment variables:**
   Copy `.env.example` to `.env` and fill in your `GEMINI_API_KEY` (and `WIKI_DUMP_PATH` / `WIKI_INDEX_PATH` if the dumps are stored outside `data/bronze/`).
3. **Download the Portuguese Wikipedia dump:**
   Download `ptwiki-latest-pages-articles-multistream.xml.bz2` (and optionally `ptwiki-latest-pages-articles-multistream-index.txt.bz2` for ~20x faster random-access seek) from [Wikimedia Dumps](https://dumps.wikimedia.org/ptwiki/latest/) and place them in `data/bronze/`.

## Usage (`wiki-er` CLI)

After running `uv sync`, the unified `wiki-er` CLI exposes all pipeline stages:

```bash
# 1. Bronze -> Silver (multistream XML seek -> cleaned Parquet)
uv run wiki-er ingest --limit 500

# 2. Silver -> Gold (contextual chunks + local E5 embeddings + DuckDB BM25 index)
uv run wiki-er index

# 3. Entity Resolution (Hybrid Vector + BM25 via RRF + Gemini Judge + Formal Metrics)
uv run wiki-er resolve --search-mode hybrid --report-json reports/eval.json --report-md reports/eval.md

# Structured JSON logs for cloud observability (CloudWatch / Datadog / ELK)
uv run wiki-er --log-level INFO --log-format json resolve --search-mode hybrid
```

## Running Tests (Two-Gear Strategy)

- **Gear 1 — Fast Unit Tests (default, offline, zero cost):**
  Uses in-memory fakes for DuckDB, E5 embeddings, and Gemini.
  ```bash
  uv run pytest
  ```
- **Gear 2 — Integration Tests (real adapters / external APIs):**
  ```bash
  uv run pytest -m integration
  ```

## Benchmarks (Epic 1 Local Baseline)

| Stage | Approach | Time | Output |
| :--- | :--- | :--- | :--- |
| Bronze → Silver | Sequential XML scan (`01_ingest_wiki_silver.py`) | 671.9 s (~11m 13s) | 508 people (7.47 MB Parquet) |
| Bronze → Silver | Multistream index `seek()` (`01b_ingest_wiki_silver_indexed.py`) | **33.67 s (~20x faster)** | 508 people (7.47 MB Parquet) |
| Silver → Gold | Local CPU E5 embeddings (`02_build_vectors_gold.py`) | 263.1 s (embed) | 5,196 chunks in DuckDB (9.26 MB) |
| RAG + Judge | Top-5 DuckDB + `gemini-3.5-flash-lite` (`04_run_entity_resolution.py`) | 37 s (10 records) | **10/10 accuracy** (TP=8, TN=2, FP=0) |
| Hybrid RAG + Judge | DuckDB Cosine + BM25 (RRF) + `wiki-er resolve` | 51.74 s (10 records, auto-recovered from HTTP 503) | **100% Precision / Recall / F1, 0% FPR** + JSON/MD reports |

## Evolution Roadmap

- **Epic 0 (Done):** Repository setup, `.gitignore`, `logbook.md`, `.agent/` rules, and dependencies.
- **Epic 1 (Done):** Procedural MVP ("Feijão com Arroz") scripts in `scripts/` + multistream index optimization + 10/10 baseline.
- **Epic 2 (Done):** Hexagonal / Clean Architecture refactoring (*Cosmic Python* under `src/wiki_er/`) + two-gear `pytest` suite.
- **Epic 3 (Done):** Hardening — hybrid search (DuckDB FTS/BM25 + vector via pure-domain RRF), formal metrics (Precision, Recall, F1, FPR) + JSON/Markdown report export, structured logging (`text`/`json`), selective Gemini retry with jitter, and unified `wiki-er` CLI (59 unit tests + 8 integration tests).
