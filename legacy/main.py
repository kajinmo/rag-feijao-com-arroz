import hashlib
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

load_dotenv()

client = genai.Client()

MODEL_CHAIN = [
    "gemini-3.5-flash-lite",  # 1º: Mais leve, rápido e com maior folga de cota
    "gemma-4-26b-a4b-it",     # 2º: Pool separado (Gemma) e leve
    "gemini-3.8-flash",       # 3º: Backup caso os dois primeiros falhem
]
EMBEDDING_MODEL = "gemini-embedding-001"
CAMINHO_VETORES_CACHE = Path("doc_vectors.npy")
CAMINHO_HASH_CACHE = Path("doc_vectors.hash")
LIMIAR_SIMILARIDADE = 0.65
TOP_K = 3

DOCUMENTO_POLITICAS = """
Política de Reembolso e Garantia:
Os clientes podem solicitar reembolso integral em até 30 dias corridos após a data de entrega, desde que o produto esteja fechado, sem uso e na embalagem original lacrada. Produtos de hardware com defeito contam com garantia limitada do fabricante de 12 meses a partir da data da compra. Os reembolsos aprovados são estornados no método de pagamento original em 5 a 7 dias úteis após a inspeção no centro de distribuição.

Política de Frete e Logística:
O frete padrão nacional leva de 3 a 5 dias úteis após a confirmação do pedido. O frete expresso para regiões metropolitanas leva de 1 a 2 dias úteis após a aprovação do pagamento. Pedidos realizados após as 14h ou em finais de semana são despachados no próximo dia útil, e o código de rastreamento é enviado automaticamente por e-mail.

Segurança da Conta e Suporte Técnico:
O suporte técnico funciona de segunda a sexta-feira, das 09h às 18h, via chat ao vivo e e-mail. Para redefinir a senha do painel administrativo, acesse Configurações > Segurança > Redefinir Credenciais e conclua a autenticação em dois fatores. As contas são bloqueadas temporariamente por 15 minutos após 5 tentativas consecutivas de login com falha para evitar acessos não autorizados.
""".strip()


@contextmanager
def medir_tempo(etapa: str):
    """Mede e registra no log o tempo de execução de uma etapa do pipeline."""
    inicio = time.perf_counter()
    yield
    duracao_ms = (time.perf_counter() - inicio) * 1000
    print(f"[LATÊNCIA] {etapa}: {duracao_ms:.1f} ms ({duracao_ms / 1000:.2f} s)")


def _eh_erro_transitorio(exc: BaseException) -> bool:
    """Retorna True se a exceção representar um erro transitório de API ou rede."""
    if isinstance(exc, errors.APIError):
        return exc.code in (429, 500, 502, 503, 504)
    msg = str(exc).lower()
    return any(term in msg for term in ("service_unavailable", "high demand", "429", "503"))


@retry(
    retry=retry_if_exception(_eh_erro_transitorio),
    stop=stop_after_attempt(2),
    wait=wait_exponential_jitter(initial=1, max=5),
    reraise=True,
)
def _chamar_modelo(model: str, prompt: str) -> str:
    """Chama um modelo generativo específico com temperatura determinística."""
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.0),
    )
    return response.text


def gerar_com_resiliencia(prompt: str) -> str:
    """Gera uma resposta percorrendo MODEL_CHAIN com retry e fallback."""
    ultimo_erro = None
    for model in MODEL_CHAIN:
        try:
            resposta = _chamar_modelo(model, prompt)
            print(f"[MODELO USADO] {model}")
            return resposta
        except Exception as exc:
            ultimo_erro = exc
            print(f"[FALLBACK] {model} falhou ({type(exc).__name__}). Tentando próximo...")
    raise RuntimeError(f"Todos os modelos falharam. Último erro: {ultimo_erro}")


def dividir_em_chunks(texto: str, tamanho_chunk: int = 220, sobreposicao: int = 40) -> list[str]:
    """Divide o texto em chunks de caracteres com sobreposição."""
    if tamanho_chunk <= 0:
        raise ValueError("tamanho_chunk deve ser positivo.")
    if sobreposicao < 0 or sobreposicao >= tamanho_chunk:
        raise ValueError("sobreposicao deve ser >= 0 e menor que tamanho_chunk.")

    normalizado = " ".join(texto.split())
    if not normalizado:
        return []

    chunks: list[str] = []
    passo = tamanho_chunk - sobreposicao
    for inicio in range(0, len(normalizado), passo):
        chunk = normalizado[inicio : inicio + tamanho_chunk].strip()
        if chunk:
            chunks.append(chunk)
        if inicio + tamanho_chunk >= len(normalizado):
            break
    return chunks


def obter_ou_gerar_indice_vetorial(chunks: list[str]) -> np.ndarray:
    """Carrega embeddings em cache se o hash dos chunks coincidir; caso contrário, regenera."""
    hash_chunks = hashlib.sha256("\n".join(chunks).encode("utf-8")).hexdigest()

    if (
        CAMINHO_VETORES_CACHE.exists()
        and CAMINHO_HASH_CACHE.exists()
        and CAMINHO_HASH_CACHE.read_text(encoding="utf-8").strip() == hash_chunks
    ):
        vetores_doc = np.load(CAMINHO_VETORES_CACHE)
        print(
            f"[CACHE] Vetores carregados de '{CAMINHO_VETORES_CACHE}' "
            f"(hash {hash_chunks[:12]}..., 0 chamadas de API)"
        )
        return vetores_doc

    with medir_tempo("Indexação (Embedding dos chunks da base)"):
        embed_docs = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=chunks,
        )
        vetores_doc = np.array([e.values for e in embed_docs.embeddings])
        np.save(CAMINHO_VETORES_CACHE, vetores_doc)
        CAMINHO_HASH_CACHE.write_text(hash_chunks, encoding="utf-8")
        print(
            f"[CACHE] '{CAMINHO_VETORES_CACHE}' e '{CAMINHO_HASH_CACHE}' regenerados "
            f"(hash {hash_chunks[:12]}...)"
        )
    return vetores_doc


def responder_pergunta(
    pergunta: str,
    chunks: list[str],
    vetores_doc: np.ndarray,
    top_k: int = TOP_K,
) -> str:
    """Executa o pipeline RAG: Recuperação -> Guardrail -> Aumento -> Geração."""
    with medir_tempo("Pipeline RAG Completo"):
        with medir_tempo("1. Embedding da pergunta"):
            embed_query = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=pergunta,
            )
            vetor_pergunta = np.array(embed_query.embeddings[0].values)

        with medir_tempo("2. Busca por similaridade de cosseno (NumPy)"):
            similaridades = np.dot(vetores_doc, vetor_pergunta) / (
                np.linalg.norm(vetores_doc, axis=1) * np.linalg.norm(vetor_pergunta)
            )
            k = min(top_k, len(chunks))
            top_indices = np.argsort(similaridades)[::-1][:k]

        print(f"Top-{k} chunks recuperados:")
        for ranking, idx in enumerate(top_indices, start=1):
            score = float(similaridades[idx])
            previa = chunks[idx][:65].replace("\n", " ")
            print(f"  Rank #{ranking} | Chunk [{idx}] | Score: {score:.4f} | Prévia: {previa}...")

        maior_score = float(similaridades[top_indices[0]])
        if maior_score < LIMIAR_SIMILARIDADE:
            print(
                f"[GUARDRAIL] Maior similaridade ({maior_score:.4f}) abaixo do limiar "
                f"{LIMIAR_SIMILARIDADE:.2f}. Pulando chamada ao LLM."
            )
            return "Informação não encontrada na base de conhecimento."

        contexto_rotulado = "\n\n".join(
            f"[Chunk {idx}]\n{chunks[idx]}" for idx in top_indices
        )
        prompt_final = f"""
Responda à pergunta do usuário usando ESTRITAMENTE apenas os chunks de contexto fornecidos abaixo.
Cite os números dos chunks utilizados na resposta (por exemplo: [Chunk 0], [Chunk 2]).
Se o contexto não contiver informações suficientes para responder, responda exatamente: "Informação não encontrada na base de conhecimento."

Contexto:
{contexto_rotulado}

Pergunta:
{pergunta}
""".strip()

        with medir_tempo("3. Geração da resposta (LLM)"):
            return gerar_com_resiliencia(prompt_final)


if __name__ == "__main__":
    chunks = dividir_em_chunks(DOCUMENTO_POLITICAS, tamanho_chunk=220, sobreposicao=40)
    print(f"Total de chunks gerados: {len(chunks)}")
    vetores_doc = obter_ou_gerar_indice_vetorial(chunks)
    print(f"Formato da matriz de embeddings: {vetores_doc.shape}\n")

    perguntas_teste = [
        "Qual é o prazo do frete expresso para regiões metropolitanas e qual o horário do suporte técnico se eu precisar redefinir minha senha?",
        "Quero uma receita de bolo de cenoura com cobertura de chocolate.",
    ]

    for i, pergunta in enumerate(perguntas_teste, start=1):
        print(f"=== TESTE {i} ===")
        print(f"Pergunta: {pergunta}")
        resposta = responder_pergunta(pergunta, chunks, vetores_doc, top_k=TOP_K)
        print(f"Resposta Final: {resposta}\n")
