# Especificação: Recorte para o Repositório de Engenharia (Data + RAG Platform)

Este documento define **exatamente o que copiar**, **o que deixar de fora** e **como definir o contrato de integração** quando o projeto for dividido em **2 repositórios / 2 times**:

- **Time de Engenharia (seu escopo):** Ingestão de dados (Bronze → Silver → Gold), limpeza, chunking, geração de embeddings, armazenamento vetorial + lexical (BM25), fusão híbrida (RRF), observabilidade (logs estruturados), testes em 2 marchas e exposição da camada de **Retrieval (Busca)**.
- **Time de Ciência de Dados (outro repositório):** Experimentação de modelos de decisão, *Reranking* (ex.: Cross-Encoder), engenharia de prompts, LLM-as-a-Judge, calibração de *thresholds* e avaliação de métricas de negócio (Entity Resolution).

---

## 1. Mapa de Fronteira entre os 2 Repositórios

```text
┌──────────────────────────────────────────────────────────────────────┐
│ REPO 1 — ENGENHARIA (Data Engineering + RAG Retrieval Platform)      │
│                                                                      │
│ [Bronze] Fonte Bruta ──▶ [Silver] Dados Limpos (Parquet)             │
│                              │                                       │
│                              ▼ Chunking + Embeddings (EmbedderPort)  │
│                          [Gold] Índice Vetorial + Lexical (BM25)     │
│                              │                                       │
│                              ▼ RetrievalService (Vetorial + BM25/RRF)│
└──────────────────────────────┼───────────────────────────────────────┘
                               │
                 ══ CONTRATO DE INTEGRAÇÃO ══
                 Input:  query_text, top_k (ex.: 20), search_mode
                 Output: list[RetrievedChunk] (id, title, text, score, metadata)
                               │
┌──────────────────────────────▼───────────────────────────────────────┐
│ REPO 2 — CIÊNCIA DE DADOS (Entity Resolution / Modeling)             │
│                                                                      │
│ [Opcional] Cross-Encoder / Reranker (Top-20 ──▶ Top-5)               │
│      │                                                               │
│      ▼ Prompt Engineering + LLM Judge / Classificador                │
│ [Veredito] is_match, matched_id, confidence_score, reasoning         │
│      │                                                               │
│      ▼ Métricas de Negócio (Precision, Recall, F1, FPR, Thresholds)  │
└──────────────────────────────────────────────────────────────────────┘
```

> **Regra de ouro da fronteira:**  
> A Engenharia responde: *"Dado um texto de busca, aqui estão os **Top-K trechos mais relevantes** com baixa latência, dados atualizados e rastreabilidade."*  
> A Ciência responde: *"Dados esses Top-K trechos e a ficha do cliente, **é a mesma pessoa ou não**?"*

---

## 2. O que COPIAR deste projeto para o Repositório de Engenharia

### Camada `domain/` (Regras puras de dados e recuperação)
| Arquivo atual | Copiar? | O que levar / ajustar no trabalho |
| :--- | :---: | :--- |
| `src/wiki_er/domain/models.py` | **Sim (parcial)** | Levar apenas os modelos de dados e busca: `RawDocument` (era `RawWikiPage`), `CleanDocument` (era `WikiArticle`), `TextChunk`, `RetrievedChunk`, `SearchMode`. **Remover** `SubjectRecord`, `EntityVerdict`, `MatchOutcome`, `ResolutionResult`, `EvaluationMetrics`. |
| `src/wiki_er/domain/chunking.py` | **Sim (100%)** | Lógica pura de *contextual chunking* com overlap sem cortar palavras no meio. Excelente ativo reutilizável para qualquer base textual. |
| `src/wiki_er/domain/retrieval.py` | **Sim (100%)** | Função pura `reciprocal_rank_fusion(...)` (RRF). Mantém a fusão híbrida determinística, rápida e testável sem depender de banco. |
| `src/wiki_er/domain/wiki_rules.py` | **Adaptar** | Substituir pelas regras de limpeza/filtro da fonte real do trabalho (ex.: normalização de texto, remoção de ruído de HTML/PDF/JSON). |

### Camada `ports/` (Contratos `typing.Protocol`)
| Arquivo atual | Copiar? | Por que manter |
| :--- | :---: | :--- |
| `src/wiki_er/ports/wiki_source.py` | **Sim (renomear)** | Renomear para `document_source.py` (`DocumentSourcePort`, `TextCleanerPort`) para desacoplar da fonte real (S3, API, banco SQL, etc.). |
| `src/wiki_er/ports/article_store.py` | **Sim (renomear)** | Renomear para `silver_store.py` (`DocumentRepositoryPort`) para salvar/ler camada Silver em Parquet/Delta. |
| `src/wiki_er/ports/embedder.py` | **Sim (100%)** | **Crucial na conversa com Ciência:** se o Cientista Sênior quiser trocar o modelo de embedding (ex.: outro modelo do MTEB ou Bedrock Titan), a Engenharia só cria 1 novo adapter implementando `EmbedderPort`. |
| `src/wiki_er/ports/vector_store.py` | **Sim (100%)** | Contrato `VectorStorePort` (`save_chunks`, `search_top_k`, `search_lexical`). Permite começar local com DuckDB e depois plugar pgvector / OpenSearch / Qdrant sem reescrever serviços. |

### Camada `services/` (Casos de uso da Engenharia)
| Arquivo atual | Copiar? | O que levar / ajustar no trabalho |
| :--- | :---: | :--- |
| `src/wiki_er/services/ingestion_service.py` | **Sim (100%)** | Orquestra Bronze → Silver via Injeção de Dependência + logs estruturados. |
| `src/wiki_er/services/indexing_service.py` | **Sim (100%)** | Orquestra Silver → Gold (chunking + embeddings + indexação vetorial/BM25). |
| *(Novo)* `retrieval_service.py` | **Criar (adaptado de `resolution_service.py`)** | Extrair apenas o método `_retrieve_candidates(...)` do atual `ResolutionService` para um **`RetrievalService.retrieve(query_text, top_k, search_mode)`** que devolve `list[RetrievedChunk]` — **sem chamar nenhum Juiz LLM**. |

### Camada `adapters/` (Infraestrutura)
| Arquivo atual | Copiar? | Observação |
| :--- | :---: | :--- |
| `src/wiki_er/adapters/parquet_store.py` | **Sim** | Persistência Silver em Parquet (`pyarrow`). |
| `src/wiki_er/adapters/e5_embedder.py` | **Sim** | Template pronto de `EmbedderPort` com lazy import (evita carregar PyTorch no `--help`). |
| `src/wiki_er/adapters/duckdb_vector_store.py` | **Sim** | Excelente para ambiente local/dev e testes rápidos (Cosine + FTS/BM25 em português). Em produção, pode coexistir com um adapter `PgVectorStore` ou `OpenSearchVectorStore`. |
| `src/wiki_er/adapters/wiki_xml_source.py` / `wikitext_cleaner.py` | **Só como referência** | No trabalho você criará o adapter da fonte real (ex.: `s3_source.py`, `postgres_source.py`). O padrão de *streaming* (memória constante) é o principal aprendizado para reaproveitar. |

### Infraestrutura Transversal, CLI e Testes
| Arquivo atual | Copiar? | Por que levar |
| :--- | :---: | :--- |
| `src/wiki_er/logging_config.py` | **Sim (100%)** | Logs estruturados em `text` (local) e `json` (pronto para AWS CloudWatch / Datadog). |
| `src/wiki_er/entrypoints/cli.py` | **Sim (parcial)** | Manter `ingest`, `index` e trocar `resolve` por `search` (para testar consultas híbridas direto no terminal). |
| `pyproject.toml` | **Sim (100%)** | Estrutura `uv` + `hatchling` + `[project.scripts]` + configuração das **2 marchas do pytest** (`addopts = "-m 'not integration'"`). |
| `tests/fakes.py` + `tests/unit/` + `tests/integration/` | **Sim (parcial)** | Copiar os Fakes e testes de `chunking`, `retrieval (RRF)`, `ingestion`, `indexing`, `cli`, `logging` e `storage_adapters`. |

---

## 3. O que NÃO copiar para o Repo de Engenharia (fica com Ciência de Dados)

Deixe fora do seu repositório para evitar sobreposição de responsabilidades e conflitos de escopo:

- `domain/prompts.py` (prompt do Juiz LLM)
- `domain/evaluation.py` (`classify_outcome`, `compute_metrics` de vereditos finais)
- `ports/judge.py` e `ports/subject_store.py` e `ports/report_exporter.py`
- `adapters/gemini_judge.py` e `adapters/csv_subject_source.py` e `adapters/report_exporter.py`
- `services/resolution_service.py` (no repo de Engenharia, ele vira apenas `RetrievalService`)
- Qualquer lógica de *Cross-Encoder / Reranking*, *thresholds* de match ou regras de negócio de KYC/Entity Resolution

> **Dica de carreira:** mesmo não colocando no seu repo, você pode **compartilhar** o padrão de retry seletivo (`gemini_judge.py`) e métricas (`evaluation.py`) como sugestão amigável caso o time de Ciência queira reaproveitar!

---

## 4. Contrato de Integração sugerido entre os 2 Repositórios

Existem 3 formas de conectar os 2 repos. Escolha com o Cientista Sênior a que melhor se encaixa na infraestrutura da empresa:

1. **Opção A — API HTTP interna (FastAPI) *(Recomendada quando há 2 repos independentes)*:**
   - Seu repo sobe um serviço fino com `POST /v1/retrieve`.
   - O time de Ciência chama via HTTP sem precisar instalar PyTorch, DuckDB ou credenciais do banco no repo deles.
2. **Opção B — Pacote Python interno (SDK versionado):**
   - Seu repo publica uma wheel interna (`company-rag-retrieval==0.1.0`) e o time de Ciência faz `from rag_retrieval import RetrievalService`.
3. **Opção C — Data Contract (Tabela Gold compartilhada):**
   - Seu repo só garante a atualização da tabela Gold (Parquet/Delta/pgvector) com schema versionado e SLA definido.

### Exemplo de Contrato JSON (`POST /v1/retrieve`) para levar pronto na reunião

**Request (Ciência → Engenharia):**
```json
{
  "query_text": "Roberto Carlos da Silva Rocha. Ex-lateral esquerdo da Seleção Brasileira.",
  "top_k": 20,
  "search_mode": "hybrid",
  "rrf_k": 60
}
```

**Response (Engenharia → Ciência):**
```json
{
  "search_mode": "hybrid",
  "embedding_model": "intfloat/multilingual-e5-small",
  "index_version": "2026-12-13",
  "latency_ms": 18.4,
  "candidates": [
    {
      "chunk_id": 1042,
      "document_id": "20485",
      "title": "Roberto Carlos (futebolista)",
      "chunk_index": 0,
      "chunk_text": "Título: Roberto Carlos (futebolista)\n\nRoberto Carlos da Silva Rocha...",
      "score": 0.03278,
      "metadata": {
        "source": "internal_kb",
        "updated_at": "2026-12-13T03:00:00Z"
      }
    }
  ]
}
```

> **Por que `top_k: 20` no exemplo?** Porque dá margem para o time de Ciência aplicar um **Cross-Encoder / Reranker** (Top-20 → Top-5) do lado deles sem nunca precisar pedir mudança na busca da Engenharia!

---

## 5. Perguntas Estratégicas para a Reunião de Alinhamento com o Cientista Sênior

Levar essas 5 perguntas objetivas mostra maturidade de Engenharia e evita retrabalho:

1. **Tamanho do pool (`top_k`):** *"Vocês pretendem aplicar um Cross-Encoder/Reranker em cima do que a busca devolver? Se sim, preferem receber Top-20 ou Top-50 da nossa busca híbrida?"*
2. **Modelo de Embedding:** *"Vocês já têm um modelo de embedding preferido no MTEB para o nosso idioma/domínio? Nossa arquitetura usa `EmbedderPort`, então conseguimos plugar o modelo que vocês validarem."*
3. **Metadados obrigatórios:** *"Além do texto e do score, quais campos de metadados precisam ir em cada chunk para o modelo de Entity Resolution de vocês (ex.: `document_id`, `updated_at`, `source`, `category`)?"*
4. **Forma de consumo:** *"Vocês preferem consumir nossa busca via API HTTP (`POST /v1/retrieve`), biblioteca Python instalada no repo de vocês, ou lendo direto da tabela Gold?"*
5. **Frescor e SLA:** *"Com que frequência a base precisa ser reindexada (diária, horária, tempo real) e qual a latência máxima aceitável por consulta?"*

---

## 6. Mapa de Adaptação: Local (Zero Cost) → AWS (Atenção a Custos)

| Camada | Neste projeto (Local) | Equivalente AWS (Custo Otimizado) | Alerta de Custo |
| :--- | :--- | :--- | :--- |
| **Bronze / Silver** | `data/bronze/`, `data/silver/*.parquet` | **Amazon S3** (com *Lifecycle Policies* para Glacier/expiração) | Free Tier (5 GB/mês no 1º ano); custo muito baixo fora dele. |
| **Ingestão / Indexação Batch** | `wiki-er ingest` / `wiki-er index` | **AWS Lambda** (jobs pequenos <15 min) ou **ECS Fargate Spot / AWS Batch Spot** | **Atenção:** ECS Fargate e AWS Batch ficam fora do Free Tier; usar **Spot** reduz até ~70%. |
| **Gold Vector + BM25** | DuckDB local (`FLOAT[384]` + FTS) | **PostgreSQL (RDS `db.t4g.micro` com `pgvector` + `tsvector`)** ou **OpenSearch** | **Alerta:** OpenSearch Serverless/Managed e **NAT Gateways** têm custo fixo relevante fora do Free Tier. Comece com RDS Free Tier (`pgvector`) ou DuckDB em S3 se o volume for pequeno/médio! |
| **Observabilidade** | `logging_config.py` (`--log-format json`) | **Amazon CloudWatch Logs** | Free Tier inclui 5 GB de ingestão/mês; JSON estruturado habilita CloudWatch Logs Insights automaticamente. |
| **Segredos** | `.env` local (nunca commitado) | **AWS Secrets Manager** ou **SSM Parameter Store (Standard)** | **Dica de custo:** SSM Parameter Store Standard é **gratuito**; Secrets Manager cobra ~US\$ 0,40/segredo/mês. |
