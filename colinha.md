embedding: converter texto para formato vetorial mais familiar para ia
similaridade de cosseno: produto escalar entre o vetor da sua pergunta e o vetor do documento
rag: funil (busca vetorial)

link oficial da Wikimedia:
https://dumps.wikimedia.org/ptwiki/latest/ptwiki-latest-pages-articles-multistream.xml.bz2

1- 'etl' do wiki - streaming bronze -> silver parquet
2- construir vetor - gold duckdb
chunking com overlap
contextual chunking
3- gerar base sintética cpf
4- faz a consulta de resolucao de entidades - Busca Vetorial + Gemini Structured Output

---

models: declaração das classes/modelos do sistema
RawWikiPage (bronze)
WikiArticle (silver)
TextChunk (texto que vai pro vetor)
CustomerRecord (base sintética cpf)
CandidateMatch

models: declaração das classes/modelos do sistema

heuristics: criterios pra "pinçar" o texto do wikipedia

chunking: regras de chunk - divisão de texto e overlaping entre os chunks

evaluation: classifica outcome - compara veredito com habarito (TP, TN, FP e FN)

prompts: LLM Juiz, que recebe os Top-5 trechos já recuperados pelo buscador e decide se é a mesma pessoa.

wiki_source.py
article_store.py
embedder.py
vector_store.py
subject_store.py
judge.py

service ("chef" - orquestrador)
ingestion_service.py — Bronze → Silver
indexing_service.py — Silver → Gold
resolution_service.py — RAG + Juiz

O conceito-chave do Passo 6: Fake vs. Mock (Cosmic Python)

Antes de abrir os arquivos, repara nessa diferença que cai muito em entrevista sênior:

Mock (unittest.mock.MagicMock): finge ser um objeto e testa se você chamou o método X com o argumento Y. Se você refatorar o código por dentro mantendo o mesmo resultado, o teste com Mock quebra à toa (teste frágil).
Fake (o que criamos em tests/fakes.py): é uma implementação real, porém simplificada em memória.
Olhe o FakeVectorStore em fakes.py: ele guarda chunks numa lista Python e calcula similaridade de cosseno de verdade com math.sqrt!
Olhe o FakeEmbedder em fakes.py: transforma palavras em um vetor normalizado de 32 números determinísticos.
E olhe o topo de todas as classes em fakes.py: NENHUMA delas herda de Protocol ou ABC! Elas simplesmente têm os métodos com o formato certo — e encaixam direto nas tomadas dos services/.

Service
A. Adapters de Ingestão (Bronze -> Silver)

- wikitext_cleaner.py - combina as duas regras puras do domínio (strip_noise_sections e normalize_plain_text) com o mwparserfromhell
- wiki_xml_source.py - strreaming em RAM
- parquet_store.py

B. Vetorização & Busca (Silver → Gold)

- e5_embedder.py — transforma texto em números
- duckdb_vector_sto-e.py — guarda esses números no banco e acha rapidamente os 5 pedaços mais parecidos com a pessoa que estamos investigando

C. Adapters de Resolução (RAG + Juiz)

- csv_subject_source.py — O Leitor da Base Interna
- gemini_judge.py — O Juiz de IA (Google Gemini)

---

O que muda quando você levar isso para a AWS (S3 + Athena + Postgres)?
Só o que você cria são novos adapters/: por exemplo, S3ParquetArticleRepository (escrevendo direto no S3 para o Athena ler via Glue Catalog) e PostgresPgVectorStore (no lugar do DuckDBVectorStore), e pluga eles no entrypoint (ou numa DAG do Airflow / task no ECS).
