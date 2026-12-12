# Guia Didático do Épico 1 — Pipeline "Feijão com Arroz"

Este documento explica, passo a passo, **o que cada script do Épico 1 faz**, **por que foi feito desse jeito** e **quais resultados reais obtivemos** na execução local.

---

## Visão Geral do Fluxo (Arquitetura Medallion Local)

```text
[Bronze] data/bronze/ptwiki-...xml.bz2  (2,8 GB compactado | 2.831.012 páginas XML)
   │
   ▼  scripts/01_ingest_wiki_silver.py
[Silver] data/silver/wiki_people.parquet (7,47 MB | 508 biografias limpas)
   │
   ▼  scripts/02_build_vectors_gold.py
[Gold]   data/gold/wiki_vectors.duckdb   (9,26 MB | 5.196 chunks + vetores FLOAT[384])
   │
   ▼  scripts/04_run_entity_resolution.py  (+ data/simulated_cpf_base.csv da Task 1.3)
[Juiz]   Busca Vetorial (Top-5) + Gemini Structured Output -> 10/10 acertos (0 FP)
```

---

## Comparação Visual: Dado Cru (Bronze) vs. Dado Limpo (Silver)

Para ver a cara exata de 1 pessoa antes e depois da Task 1.1, abra estes dois exemplos reais gerados do dump (`A. J. Ayer`, `page_id=272`):
- **Bronze (XML cru original):** [`docs/examples/bronze_sample_person.xml`](examples/bronze_sample_person.xml)
  - Mostra as tags reais da Wikipedia: `<page>`, `<title>`, `<ns>`, `<id>`, `<revision>`, `<text>` (com Wikitext cheio de `{{...}}`, `[[...]]`, `== Referências ==`, `[[Categoria:...]]`).
- **Silver (texto limpo salvo no Parquet):** [`docs/examples/silver_sample_person.txt`](examples/silver_sample_person.txt)
  - Mostra o resultado após remover seções de ruído e marcações de Wikitext: apenas prosa limpa pronta para chunking e embeddings.

---

## Task 1.1 — Ingestão Bronze → Silver (`scripts/01_ingest_wiki_silver.py`)

### O que faz
Lê o dump completo da Wikipedia em português (`.xml.bz2`, ~2,8 GB compactado / >10 GB descompactado), filtra apenas **biografias de pessoas**, limpa toda a marcação Wikitext e salva o resultado em formato colunar **Parquet**.

### Conceitos-chave aplicados
1. **Streaming com RAM constante (`bz2.open` + `ET.iterparse` + `root.clear()`):**
   - Em vez de carregar 10 GB na memória RAM, lemos uma tag `<page>` por vez e limpamos a árvore XML (`root.clear()`) imediatamente após processar cada página.
2. **Por que 2.831.012 páginas viraram 508 pessoas?**
   - O dump inteiro contém **2.831.012 tags `<page>`**, que misturam:
     - ~1,1 milhão de artigos reais (`<ns>0</ns>`) sobre todos os assuntos (cidades, filmes, animais, pessoas, etc.);
     - ~1+ milhão de páginas de redirecionamento (`<redirect />`, ex.: `Luiza Helena Trajano` → `Luiza Trajano`);
     - Centenas de milhares de páginas administrativas (`<ns>` diferente de `0`: Categorias, Predefinições, Ajuda, Discussões).
   - Aplicamos dois filtros:
     - **Domínio:** apenas `<ns>0</ns>`, sem `<redirect />` e com marcadores de biografia (`[[Categoria:Nascidos em`, `[[Categoria:Pessoas vivas]]`, `{{Info/Biografia`, etc.).
     - **Volume para o MVP (`--limit 500`):** coletamos as **primeiras 500 pessoas** que apareceram no dump **+ os títulos obrigatórios da nossa base de teste** (8 encontrados) = **508 pessoas na Silver**.
3. **Limpeza de Wikitext em 3 passos:**
   - Corta tudo a partir de `== Referências ==`, `== Ligações externas ==`, `== Ver também ==` e `== Bibliografia ==`.
   - Usa `mwparserfromhell` para transformar links (`[[Brasil|brasileiro]]` → `brasileiro`) e remover templates/infoboxes (`{{...}}`).
   - Remove linhas residuais de `Categoria:` / `Ficheiro:` e espaços extras.

### Resultados reais obtidos (Jeito 1 — varredura sequencial)
- **Páginas escaneadas:** `2.831.012`
- **Pessoas salvas na Silver:** `508` (500 comuns + 8 obrigatórias de teste)
- **Tamanho do Parquet:** `7,47 MB` (compressão Snappy, schema tipado via PyArrow)
- **Tempo total:** `671,9 s` (~11m 13s) com consumo de RAM baixo e constante
- **Títulos obrigatórios encontrados (8/9):** `Ayrton Senna`, `Fernanda Montenegro`, `Roberto Carlos`, `Silvio Santos`, `Gugu Liberato`, `Simone Tebet`, `Roberto Carlos (futebolista)` e `Daniel Vorcaro` (`Luiza Helena Trajano` não entrou por ser redirecionamento na `ptwiki`).

---

## Task 1.2 — Chunking & Vetorização → Gold (`scripts/02_build_vectors_gold.py`)

### O que faz
Lê o Parquet Silver (`data/silver/wiki_people.parquet`), quebra cada biografia em pedaços menores (**chunks**), gera os **vetores numéricos (embeddings)** localmente na CPU (custo zero) e grava tudo em uma tabela do **DuckDB** (`data/gold/wiki_vectors.duckdb`).

### Conceitos-chave aplicados
1. **Perfilamento antes de configurar parâmetros:**
   - Os 508 artigos somavam **12,7 milhões de caracteres** (média ~25.000 por artigo). Como o resumo + carreira principal de uma biografia está no início do artigo, limitamos por padrão a `max_chars_per_article=8000` (configurável via CLI) para manter a vetorização rápida em CPU.
2. **Chunking com Overlap (`chunk_size=800`, `chunk_overlap=150`):**
   - Quebra sempre em espaços (sem cortar palavras ao meio) e repete 150 caracteres entre chunks consecutivos para não perder sentido nas fronteiras.
3. **Contextual Chunking:**
   - Injeta `Título: <nome>\n\n` no início de cada chunk para que trechos do meio de artigos longos nunca percam a referência de quem está sendo descrito.
4. **Regra da família E5 (`intfloat/multilingual-e5-small`):**
   - Documentos/chunks recebem o prefixo `"passage: "` na hora de gerar o embedding (384 dimensões, normalizados L2).
5. **Escrita em lote no DuckDB (`FLOAT[384]` via PyArrow):**
   - Empacota os vetores em `FixedSizeListArray` do PyArrow, gravando direto como coluna nativa `FLOAT[384]` no DuckDB em frações de segundo.

### Resultados reais obtidos
- **Artigos processados:** `508`
- **Chunks armazenados no DuckDB:** `5.196`
- **Tipo da coluna de vetor:** `FLOAT[384]`
- **Tempo de embedding (CPU local):** `263,1 s` (~4m 23s) | **Total (com download do modelo):** `287,1 s`
- **Tamanho do arquivo Gold (`wiki_vectors.duckdb`):** `9,26 MB`

---

## Task 1.3 — Base Interna Simulada (`scripts/03_generate_cpf_base.py`)

### O que faz
Gera o arquivo versionado [`data/simulated_cpf_base.csv`](../data/simulated_cpf_base.csv) com **10 clientes fictícios** (CPFs 100% sintéticos) e a coluna gabarito `expected_wiki_title` para testar cenários difíceis de Entity Resolution:
- **Executivo:** `Daniel Vorcaro`
- **Nome civil vs. artístico (3 casos):** `Antônio Augusto Moraes Liberato` (Gugu), `Senor Abravanel` (Silvio Santos), `Arlette Pinheiro Esteves da Silva` (Fernanda Montenegro)
- **Homônimos reais (2 casos):** `Roberto Carlos Braga` (cantor) vs. `Roberto Carlos da Silva Rocha` (ex-jogador)
- **Artigos longos (2 casos):** `Simone Nassar Tebet`, `Ayrton Senna da Silva`
- **Casos negativos (2 casos):** `Carlos Eduardo Mendes Ferreira` (pessoa comum) e `Roberto Carlos Oliveira dos Santos` (**armadilha de homônimo**: dentista em Curitiba — não é o cantor nem o jogador!)

---

## Task 1.4 — RAG + LLM Juiz (`scripts/04_run_entity_resolution.py`)

### O que faz
Para cada linha da base interna simulada:
1. Monta a consulta com o prefixo obrigatório `"query: "` (`query: <nome>. <contexto>`) e gera o embedding local.
2. Executa busca vetorial no DuckDB usando `array_cosine_similarity(embedding, CAST(? AS FLOAT[384]))` para recuperar os **Top-5** trechos mais parecidos.
3. Envia o registro interno + os 5 trechos para o **Gemini (`gemini-3.5-flash-lite`)** com `temperature=0.0` e **Structured Output (Pydantic)** exigindo o JSON tipado:
   - `is_match: bool`
   - `matched_title: str | None`
   - `confidence_score: float`
   - `reasoning: str`
4. Compara o veredito do Juiz com o gabarito (`expected_wiki_title`) e classifica em **TP** (True Positive), **TN** (True Negative), **FP** (False Positive), **FN** (False Negative) ou **WRONG ENTITY**.

### Resultados reais obtidos
- **Tempo total (10 registros):** `37 s` (custo R$ 0 no free tier)
- **Placar final:** **10/10 acertos** (`TP=8`, `TN=2`, `FP=0`, `FN=0`, `WRONG_ENTITY=0`)
- **Destaques didáticos:**
  - Em `CUST-004` (`Arlette Pinheiro Esteves da Silva`), o Top-1 do vetor foi `Marcos Bernstein` (roteirista de *Central do Brasil*), mas o **Top-5** trouxe `Fernanda Montenegro` e o LLM Juiz escolheu a pessoa certa (**Recall do vetor + Precisão do Juiz**).
  - Em `CUST-010` (`Roberto Carlos Oliveira dos Santos`, dentista em Curitiba), o artigo do cantor `Roberto Carlos` veio no Top-5, mas o LLM Juiz rejeitou corretamente (`is_match=False`), evitando um Falso Positivo.
