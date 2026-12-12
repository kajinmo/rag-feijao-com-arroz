"""Pure domain prompt builders for the LLM Entity Resolution Judge."""

from __future__ import annotations

from collections.abc import Sequence

from wiki_er.domain.models import RetrievedChunk, SubjectRecord


def build_judge_prompt(
    subject: SubjectRecord,
    retrieved_chunks: Sequence[RetrievedChunk],
) -> str:
    """Build the Entity Resolution prompt combining a subject record and Top-K chunks.

    The prompt instructions are written in Portuguese because both the internal
    subject registry and the Portuguese Wikipedia passages are in Portuguese.
    """
    formatted_passages = [
        (
            f'[Trecho {idx} | Artigo: "{chunk.title}" | Similaridade: {chunk.similarity:.3f}]\n'
            f"{chunk.chunk_text}"
        )
        for idx, chunk in enumerate(retrieved_chunks, start=1)
    ]
    passages_block = (
        "\n\n---\n\n".join(formatted_passages)
        if formatted_passages
        else "(Nenhum trecho recuperado)"
    )

    return f"""Você é um auditor rigoroso de Resolução de Entidades (Entity Resolution / KYC).
Sua tarefa é decidir se o REGISTRO INTERNO abaixo corresponde à MESMA PESSOA FÍSICA descrita em algum dos TRECHOS DA WIKIPEDIA recuperados.

Regras obrigatórias:
1. Só marque `is_match = true` se houver evidência consistente de que é a MESMA pessoa (ex.: nome civil/nascimento compatível, profissão, empresas, cargos, cidade ou trajetória compatíveis).
2. Cuidado extremo com HOMÔNIMOS: ter o mesmo nome NÃO basta! Se o registro interno descreve um profissional comum (ex.: dentista, analista) e a Wikipedia descreve um cantor/jogador famoso com o mesmo nome, marque `is_match = false` e `matched_title = null`.
3. Nomes civis vs. nomes artísticos SÃO válidos como match quando o artigo da Wikipedia confirma o nome de nascimento/civil ou a biografia bate claramente (ex.: Senor Abravanel -> Silvio Santos).
4. Quando `is_match = true`, preencha `matched_title` copiando EXATAMENTE o valor de `Artigo` mostrado no cabeçalho do trecho vencedor.
5. Quando `is_match = false`, `matched_title` DEVE ser `null`.

=== REGISTRO INTERNO ===
Nome completo: {subject.full_name}
Contexto cadastral: {subject.context}

=== TRECHOS DA WIKIPEDIA RECUPERADOS (TOP-K) ===
{passages_block}
"""
