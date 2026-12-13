# Logbook — `wiki-entity-resolution-rag`

Diário de bordo de decisões técnicas, experimentos, métricas e aprendizados ao longo da construção do projeto de **Resolução de Entidades (Entity Resolution)** com RAG local.

---

## Status dos Épicos

- [x] **Épico 0:** Setup, governança (`logbook.md`, `.agent`), `.gitignore` e dependências.
- [x] **Épico 1:** MVP "Feijão com Arroz" (scripts procedurais Bronze → Silver → Gold → RAG Juiz).
- [x] **Épico 2:** Refatoração para Arquitetura Limpa / Hexagonal (*Cosmic Python*) + testes em 2 marchas.
- [x] **Épico 3:** Hardening (busca híbrida BM25 + vetorial via RRF, métricas formais + relatórios JSON/Markdown, logging estruturado, retry seletivo com jitter e CLI `wiki-er`).

---

## Registro de Decisões Técnicas (Mini-ADRs)

| Data | Decisão | Motivo | Trade-off / Evolução Futura |
| :--- | :--- | :--- | :--- |
| 2026-12-11 | Arquitetura Medallion local (`Bronze: .xml.bz2` → `Silver: Parquet` → `Gold: DuckDB`) | Separar ingestão pesada de vetorização e consulta; permite reprocessar embeddings sem reler o XML gigante. | Em produção (AWS), Bronze/Silver ficariam no S3 e o processamento em ECS Fargate ou Batch. |
| 2026-12-11 | Embeddings locais com `intfloat/multilingual-e5-small` (384 dims) | Custo zero, excelente desempenho em português e sem risco de rate limit em batch. | Exige prefixos obrigatórios `"passage: "` (docs) e `"query: "` (buscas). |
| 2026-12-11 | Ingestão XML em streaming (`bz2.open` + `iterparse` + `elem.clear()`) | Evitar *Out of Memory* ao ler um dump de ~10 GB descompactado. | Começamos pelo **Jeito 1** (varredura simples com `LIMIT` + `REQUIRED_TITLES`) e depois evoluiremos para o **Jeito 2** (pulo direto via `multistream-index.txt.bz2`). |
| 2026-12-11 | Comentários didáticos em português no Épico 1 | Facilitar o aprendizado durante o MVP; código, nomes e docstrings permanecem em inglês. | No Épico 2, revisar e padronizar 100% dos comentários técnicos para inglês (padrão portfólio). |
| 2026-12-12 | Arquitetura Hexagonal (`src/wiki_er/`) com `typing.Protocol` (sem `ABC`) | Isolar regras puras (`domain/`) de I/O pesado (`adapters/`) via tipagem estrutural e Injeção de Dependência, permitindo Fakes em memória sem herança rígida. | Mantida compatibilidade de schema com Parquet Silver e DuckDB Gold do Épico 1; `scripts/` preservados como referência histórica. |
| 2026-12-12 | Lazy import do `sentence-transformers` + `hatchling` em `pyproject.toml` | Evitar carga de ~10s do PyTorch no startup/CLI (`--help`) e tornar `wiki_er` um pacote instalável editável via `uv sync`. | PyTorch só é importado na primeira chamada de `embed_passages` ou `embed_query`. |
| 2026-12-13 | Busca Híbrida com RRF em vez de Reranking com Cross-Encoder | RRF é determinístico, instantâneo (~ms) e custo zero de RAM/CPU para fundir busca vetorial + lexical; suficiente para garantir alto recall no Top-5 antes do Gemini Juiz. | **Lembrete futuro:** caso outro time ou uma próxima fase queira adicionar um estágio de Cross-Encoder (*Multi-Stage Retrieval*), basta plugar uma nova `RerankerPort` entre o RRF (Top-20) e o `EntityJudgePort` (Top-5) sem alterar o domínio. |

---

## Benchmarks & Experimentos

| Experimento | Etapa | Tempo | RAM / Recursos | Observações |
| :--- | :--- | :--- | :--- | :--- |
| Ingestão Jeito 1 (varredura sequencial) | Task 1.1 | 671.9 s (~11m 13s) | RAM constante (streaming) | 2.831.012 páginas lidas; 508 pessoas salvas (7,47 MB Parquet); 8/9 títulos obrigatórios encontrados (`Luiza Helena Trajano` era redirect na ptwiki) |
| Ingestão Jeito 2 (multistream index seek) | Evolução 1.1 | 33.67 s (~20x mais rápido!) | RAM constante + 6 `seek()` diretos | Mesmas 508 pessoas (7,47 MB Parquet); Fase A: 27,12s (10.825 páginas) + Fase B: 6,54s (índice + seek direto até byte 2.785.502.330) |
| Vetorização local (`multilingual-e5-small`) | Task 1.2 | 263.1 s (embed) / 287.1 s (total) | CPU local, custo R$ 0 | 5.196 chunks de 508 artigos (`max_chars=8000`, `size=800`, `overlap=150`); `FLOAT[384]`; DuckDB com 9,26 MB |
| Avaliação RAG + Gemini Juiz (MVP) | Task 1.4 | 37 s (10 registros) | `gemini-3.5-flash-lite` (free tier) + DuckDB Top-5 | **10/10 acertos** (TP=8, TN=2, FP=0, FN=0, WRONG_ENTITY=0) |
| Avaliação Híbrida (BM25 + Vetorial via RRF) | Épico 3 (`wiki-er resolve`) | 51.74 s (10 registros, com recuperação automática de 503) | `gemini-3.5-flash-lite` + DuckDB Cosine + FTS BM25 + RRF | **Accuracy 100%, Precision 100%, Recall 100%, F1 100%, FPR 0%** (TP=8, TN=2, FP=0, FN=0, WRONG=0); relatórios JSON e Markdown exportados |

---

## Diário de Sessões

### 2026-12-11 — Épico 0 (Setup e Alinhamento)
- Arquivos do protótipo antigo movidos para `legacy/`.
- Estrutura Medallion criada (`data/bronze`, `data/silver`, `data/gold`) e protegida no `.gitignore`.
- Criados `.env.example`, `logbook.md` e `.agent/rules/project-context.md`.
- Dependências do Épico 1 adicionadas via `uv`.
- **Próximo passo:** Iniciar **Task 1.1** (`scripts/01_ingest_wiki_silver.py`) assim que o dump `.xml.bz2` estiver disponível em `data/bronze/`.

### 2026-12-12 — Épico 2 (Refatoração para Arquitetura Hexagonal / *Cosmic Python*)
- Pacote `src/wiki_er/` estruturado em 5 camadas: `domain/`, `ports/`, `services/`, `adapters/` e `entrypoints/` (instalado em modo editável via `hatchling` no `pyproject.toml`).
- Refinamento de *Ubiquitous Language* no domínio: `wiki_rules.py`, `prompts.py`, `evaluation.py`, `SubjectRecord` e `RetrievedChunk`.
- Bug real capturado pelos testes unitários do domínio: corrigido corte no meio de palavra ao recuar `chunk_overlap` em `chunk_text_with_overlap`.
- Suíte de testes em 2 marchas implementada com `pytest`:
  - **Marcha 1 (`uv run pytest`):** 41 testes unitários rápidos com Fakes em memória (`tests/fakes.py`), sem DuckDB/E5/Gemini.
  - **Marcha 2 (`uv run pytest -m integration`):** 5 testes de integração locais (Parquet, DuckDB, CSV, `mwparserfromhell`, `.bz2` multistream `seek()`) + 2 smoke tests opt-in de E5 e Gemini.
- Todo código, docstrings e comentários inline em `src/wiki_er/` e `tests/` padronizados em inglês.
- **Próximo passo:** Aguardar aprovação para iniciar o **Épico 3** (busca híbrida, métricas formais, logging estruturado, CLI).

### 2026-12-13 — Épico 3 (Hardening para Produção / Portfólio)
- **Busca Híbrida + RRF:** criada função pura `reciprocal_rank_fusion` em `domain/retrieval.py`, evoluído `VectorStorePort` com `search_lexical`, implementado BM25 em português (`stemmer='portuguese'`, `strip_accents=1`) no `DuckDBVectorStore` com criação sob demanda do índice FTS para bancos Gold legados, e adicionado `SearchMode` (`HYBRID` / `VECTOR`) no `ResolutionService`.
- **Métricas Formais + Relatórios:** implementado `EvaluationMetrics` + `compute_metrics` (Accuracy, Precision, Recall, F1, FPR penalizando `WRONG_ENTITY`) e exportação estruturada em JSON e Markdown via `ReportExporterPort` / `FileReportExporter`.
- **Observabilidade e Resiliência:** criado `logging_config.py` (formato `text` e `json`), instrumentados os 3 serviços e aplicado retry seletivo com *random exponential backoff (jitter)* no `GeminiEntityJudge` (validado ao vivo recuperando de HTTP 503 durante o benchmark!).
- **CLI Unificada (`wiki-er`):** criada `entrypoints/cli.py` com subcomandos `ingest`, `index` e `resolve` registrados via `[project.scripts]` no `pyproject.toml`.
- **Suíte 2 Marchas verificada:** Marcha 1 (**59/59** em 1,30s) + Marcha 2 (**8/8** em 44,56s).
