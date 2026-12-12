"""Opt-in integration smoke tests for E5 local embeddings and Google Gemini API.

These tests are excluded from the default `uv run pytest` run via pyproject.toml.
Run explicitly with:
    uv run pytest -m integration tests/integration/test_e5_and_gemini.py
"""

from __future__ import annotations

import math
import os

import pytest
from dotenv import load_dotenv

from wiki_er.adapters.e5_embedder import DEFAULT_E5_DIM, E5LocalEmbedder
from wiki_er.adapters.gemini_judge import GeminiEntityJudge
from wiki_er.domain.models import RetrievedChunk, SubjectRecord

pytestmark = pytest.mark.integration


def test_e5_local_embedder_produces_normalized_384_dim_vectors() -> None:
    embedder = E5LocalEmbedder()
    passages = embedder.embed_passages(
        [
            "Título: Ayrton Senna\n\nPiloto brasileiro tricampeão mundial de Fórmula 1.",
            "Título: Silvio Santos\n\nApresentador de televisão e fundador do SBT.",
        ]
    )
    query = embedder.embed_query("Ayrton Senna da Silva. Piloto de automobilismo.")

    assert len(passages) == 2
    assert len(passages[0]) == DEFAULT_E5_DIM
    assert len(query) == DEFAULT_E5_DIM

    # Verify L2 normalization (~1.0)
    norm = math.sqrt(sum(v * v for v in query))
    assert abs(norm - 1.0) < 1e-3

    # Query about Ayrton Senna must be closer to Senna's passage than Silvio Santos's.
    sim_senna = sum(a * b for a, b in zip(query, passages[0], strict=True))
    sim_silvio = sum(a * b for a, b in zip(query, passages[1], strict=True))
    assert sim_senna > sim_silvio


def test_gemini_entity_judge_returns_valid_verdict() -> None:
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        pytest.skip("GEMINI_API_KEY not configured in environment.")

    judge = GeminiEntityJudge(api_key=api_key)
    subject = SubjectRecord(
        record_id="SMOKE-001",
        full_name="Senor Abravanel",
        cpf="000.000.000-00",
        context="Empresário e apresentador de TV fundador do SBT.",
        expected_wiki_title="Silvio Santos",
    )
    chunks = [
        RetrievedChunk(
            title="Silvio Santos",
            chunk_index=0,
            chunk_text=(
                "Título: Silvio Santos\n\n"
                "Senor Abravanel, mais conhecido pelo nome artístico Silvio Santos, "
                "foi um apresentador de televisão e empresário brasileiro, fundador do SBT."
            ),
            similarity=0.91,
        )
    ]

    verdict = judge.judge(subject, chunks)

    assert verdict.is_match is True
    assert verdict.matched_title == "Silvio Santos"
    assert 0.0 <= verdict.confidence_score <= 1.0
    assert len(verdict.reasoning.strip()) > 0
