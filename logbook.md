# Logbook — `wiki-entity-resolution-rag`

Diário de bordo de decisões técnicas, experimentos, métricas e aprendizados ao longo da construção do projeto de **Resolução de Entidades (Entity Resolution)** com RAG local.

---

## Status dos Épicos

- [x] **Épico 0:** Setup, governança (`logbook.md`, `.agent`), `.gitignore` e dependências.
- [x] **Épico 1:** MVP "Feijão com Arroz" (scripts procedurais Bronze → Silver → Gold → RAG Juiz).
- [ ] **Épico 2:** Refatoração para Arquitetura Limpa / Hexagonal (*Cosmic Python*) + testes em 2 marchas.
- [ ] **Épico 3:** Hardening (busca híbrida, métricas formais, logging estruturado, retry/rate-limit, CLI).

---

## Registro de Decisões Técnicas (Mini-ADRs)

| Data | Decisão | Motivo | Trade-off / Evolução Futura |
| :--- | :--- | :--- | :--- |
| 2026-12-11 | Arquitetura Medallion local (`Bronze: .xml.bz2` → `Silver: Parquet` → `Gold: DuckDB`) | Separar ingestão pesada de vetorização e consulta; permite reprocessar embeddings sem reler o XML gigante. | Em produção (AWS), Bronze/Silver ficariam no S3 e o processamento em ECS Fargate ou Batch. |
| 2026-12-11 | Embeddings locais com `intfloat/multilingual-e5-small` (384 dims) | Custo zero, excelente desempenho em português e sem risco de rate limit em batch. | Exige prefixos obrigatórios `"passage: "` (docs) e `"query: "` (buscas). |
| 2026-12-11 | Ingestão XML em streaming (`bz2.open` + `iterparse` + `elem.clear()`) | Evitar *Out of Memory* ao ler um dump de ~10 GB descompactado. | Começamos pelo **Jeito 1** (varredura simples com `LIMIT` + `REQUIRED_TITLES`) e depois evoluiremos para o **Jeito 2** (pulo direto via `multistream-index.txt.bz2`). |
| 2026-12-11 | Comentários didáticos em português no Épico 1 | Facilitar o aprendizado durante o MVP; código, nomes e docstrings permanecem em inglês. | No Épico 2, revisar e padronizar 100% dos comentários técnicos para inglês (padrão portfólio). |

---

## Benchmarks & Experimentos

| Experimento | Etapa | Tempo | RAM / Recursos | Observações |
| :--- | :--- | :--- | :--- | :--- |
| Ingestão Jeito 1 (varredura sequencial) | Task 1.1 | 671.9 s (~11m 13s) | RAM constante (streaming) | 2.831.012 páginas lidas; 508 pessoas salvas (7,47 MB Parquet); 8/9 títulos obrigatórios encontrados (`Luiza Helena Trajano` era redirect na ptwiki) |
| Ingestão Jeito 2 (multistream index seek) | Evolução 1.1 | 33.67 s (~20x mais rápido!) | RAM constante + 6 `seek()` diretos | Mesmas 508 pessoas (7,47 MB Parquet); Fase A: 27,12s (10.825 páginas) + Fase B: 6,54s (índice + seek direto até byte 2.785.502.330) |
| Vetorização local (`multilingual-e5-small`) | Task 1.2 | 263.1 s (embed) / 287.1 s (total) | CPU local, custo R$ 0 | 5.196 chunks de 508 artigos (`max_chars=8000`, `size=800`, `overlap=150`); `FLOAT[384]`; DuckDB com 9,26 MB |
| Avaliação RAG + Gemini Juiz (MVP) | Task 1.4 | 37 s (10 registros) | `gemini-3.5-flash-lite` (free tier) + DuckDB Top-5 | **10/10 acertos** (TP=8, TN=2, FP=0, FN=0, WRONG_ENTITY=0) |

---

## Diário de Sessões

### 2026-12-11 — Épico 0 (Setup e Alinhamento)
- Arquivos do protótipo antigo movidos para `legacy/`.
- Estrutura Medallion criada (`data/bronze`, `data/silver`, `data/gold`) e protegida no `.gitignore`.
- Criados `.env.example`, `logbook.md` e `.agent/rules/project-context.md`.
- Dependências do Épico 1 adicionadas via `uv`.
- **Próximo passo:** Iniciar **Task 1.1** (`scripts/01_ingest_wiki_silver.py`) assim que o dump `.xml.bz2` estiver disponível em `data/bronze/`.
