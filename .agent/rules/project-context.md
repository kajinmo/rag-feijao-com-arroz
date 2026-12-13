# Project Context: `wiki-entity-resolution-rag`

## Mission
Build a zero-cost, local Data Engineering + AI Engineering project for **Entity Resolution**: matching a simulated internal customer base (Name + synthetic CPF + cadastral context) against Portuguese Wikipedia (`ptwiki`) biography articles using RAG (local vector search in DuckDB + Gemini LLM-as-a-Judge with Pydantic Structured Output).

## Tech Stack & Constraints
- **Language & Packaging:** Python 3.12+ managed with `uv`.
- **Data Pipeline (Local Medallion):**
  - Bronze: Local `ptwiki-latest-pages-articles-multistream.xml.bz2` (never commit to Git).
  - Silver: Cleaned people articles in `data/silver/wiki_people.parquet`.
  - Gold: Contextual chunks + 384-dim embeddings in `data/gold/wiki_vectors.duckdb`.
- **AI Stack (Zero Cost):**
  - Embeddings: Local `sentence-transformers` using `intfloat/multilingual-e5-small` (always use `"passage: "` prefix for chunks and `"query: "` prefix for search queries).
  - LLM Judge: Google Gemini API (`google-genai`, free tier via `GEMINI_API_KEY` in `.env`) + `pydantic` Structured Output.

## Evolution Roadmap (Strict — Do NOT Skip Epics)
1. **Epic 0 (Done):** Repository hygiene, `.gitignore`, `logbook.md`, `.agent/` rules, dependencies.
2. **Epic 1 (Done):** Procedural "Feijão com Arroz" MVP in `scripts/` (Tasks 1.1 → 1.4).
3. **Epic 2 (Done):** Refactored to Hexagonal / Clean Architecture (*Cosmic Python* under `src/wiki_er/`: `domain/`, `ports/`, `adapters/`, `services/`, `entrypoints/`) + two-gear test suite.
4. **Epic 3 (Done):** Hardening — hybrid search (DuckDB FTS/BM25 + vector via pure-domain RRF), formal evaluation metrics (Precision, Recall, F1, FPR) + JSON/Markdown report export, structured logging, selective Gemini retry with jitter, and unified `wiki-er` CLI.

## Testing & Commit Workflow (Two-Gear Rule)
- **During development (Low Gear):** Run `uv run pytest` (fast, offline unit tests with in-memory fakes; integration tests deselected by default).
- **Before every commit (Low + High Gear):** Run BOTH `uv run pytest` AND `uv run pytest -m integration` so real adapters (Parquet, DuckDB, XML multistream, E5, Gemini) are verified before committing code changes.

## Language & Style Conventions
- **Chat, explanations, and `logbook.md`:** Strictly Portuguese (Brazil).
- **Code identifiers, docstrings, commits, and `README.md`:** Strictly English.
- **Inline comments:** Didactic Portuguese comments are allowed during Epic 1 for learning purposes; migrate all inline comments to English during Epic 2 refactoring.
