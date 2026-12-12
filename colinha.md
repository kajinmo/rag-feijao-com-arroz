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
