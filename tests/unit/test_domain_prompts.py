"""Unit tests for LLM Judge prompt builders."""

from __future__ import annotations

from wiki_er.domain.models import RetrievedChunk, SubjectRecord
from wiki_er.domain.prompts import build_judge_prompt


def test_build_judge_prompt_includes_subject_details_and_retrieved_chunks() -> None:
    subject = SubjectRecord(
        record_id="CUST-010",
        full_name="Roberto Carlos Oliveira dos Santos",
        cpf="999.999.999-99",
        context="Cirurgião-dentista em Curitiba.",
    )
    chunks = [
        RetrievedChunk(
            title="Roberto Carlos",
            chunk_index=0,
            chunk_text="Título: Roberto Carlos\n\nCantor e compositor brasileiro.",
            similarity=0.842,
        )
    ]

    prompt = build_judge_prompt(subject, chunks)

    assert "Roberto Carlos Oliveira dos Santos" in prompt
    assert "Cirurgião-dentista em Curitiba." in prompt
    assert '[Trecho 1 | Artigo: "Roberto Carlos" | Similaridade: 0.842]' in prompt
    assert "Cantor e compositor brasileiro." in prompt


def test_build_judge_prompt_handles_empty_retrieved_chunks() -> None:
    subject = SubjectRecord(
        record_id="CUST-099",
        full_name="Pessoa Comum",
        cpf="111.111.111-11",
        context="Analista financeiro em Campinas.",
    )

    prompt = build_judge_prompt(subject, [])

    assert "Pessoa Comum" in prompt
    assert "(Nenhum trecho recuperado)" in prompt
