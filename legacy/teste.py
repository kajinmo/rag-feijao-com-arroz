import os
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

import time
from contextlib import contextmanager

from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

inicio_total = time.perf_counter()

load_dotenv()
client = genai.Client()

# Cadeia de disponibilidade: do principal recomendado para os pools alternativos
MODEL_CHAIN = [
    "gemini-3.5-flash-lite",  # 1º: Mais leve, rápido e com maior folga de cota no free tier
    "gemma-4-26b-a4b-it",     # 2º: Pool separado (Gemma) e arquitetura MoE super leve
    "gemini-3.8-flash",       # 3º: Backup de alta capacidade caso os dois primeiros falhem
]

@contextmanager
def medir_tempo(etapa: str):
    inicio = time.perf_counter()
    yield
    duracao_ms = (time.perf_counter() - inicio) * 1000
    print(f"[LATÊNCIA] {etapa}: {duracao_ms:.1f} ms ({duracao_ms / 1000:.2f} s)")


def is_transient_error(exc: BaseException) -> bool:
    if isinstance(exc, errors.APIError):
        return exc.code in (429, 500, 502, 503, 504)
    msg = str(exc).lower()
    return any(term in msg for term in ("service_unavailable", "high demand", "429", "503"))


@retry(
    retry=retry_if_exception(is_transient_error),
    stop=stop_after_attempt(2),  # 2 tentativas rápidas por modelo antes de trocar
    wait=wait_exponential_jitter(initial=1, max=5),
    reraise=True,
)
def _call_model(model: str, prompt: str) -> str:
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.0),
    )
    return response.text


def generate_resilient(prompt: str) -> str:
    last_error = None
    for model in MODEL_CHAIN:
        try:
            return _call_model(model, prompt)
        except Exception as exc:
            last_error = exc
            print(f"[FALLBACK] {model} falhou ({type(exc).__name__}). Tentando próximo...")
    raise RuntimeError(f"Todos os modelos da cadeia falharam. Último erro: {last_error}")


if __name__ == "__main__":
    with medir_tempo("Pipeline Completo"):

        with medir_tempo("1. Embedding da pergunta"):
            embed_query = client.models.embed_content(
                model="gemini-embedding-001",
                contents=pergunta,
            )
            query_vector = np.array(embed_query.embeddings[0].values)

        with medir_tempo("2. Busca por similaridade (NumPy)"):
            similaridades = np.dot(doc_vectors, query_vector) / (
                np.linalg.norm(doc_vectors, axis=1) * np.linalg.norm(query_vector)
            )
            melhor_idx = int(np.argmax(similaridades))

        with medir_tempo("3. Geração da resposta (LLM)"):
            resposta = generate_resilient(prompt_final)