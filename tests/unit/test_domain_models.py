"""Unit tests for pure domain models and invariants."""

from __future__ import annotations

import pytest

from wiki_er.domain.models import EntityVerdict, SubjectRecord, WikiArticle


def test_wiki_article_char_count_reflects_clean_text_length() -> None:
    article = WikiArticle(page_id=42, title="Ayrton Senna", clean_text="Piloto brasileiro.")
    assert article.char_count == len("Piloto brasileiro.")


def test_subject_record_query_text_combines_name_and_context() -> None:
    subject = SubjectRecord(
        record_id="CUST-001",
        full_name="Senor Abravanel",
        cpf="000.000.000-00",
        context="Empresário e apresentador de TV.",
    )
    assert subject.query_text == "Senor Abravanel. Empresário e apresentador de TV."


def test_entity_verdict_accepts_valid_match_and_non_match() -> None:
    match = EntityVerdict(
        is_match=True,
        matched_title="Silvio Santos",
        confidence_score=0.98,
        reasoning="Nome civil compatível.",
    )
    non_match = EntityVerdict(
        is_match=False,
        matched_title=None,
        confidence_score=0.95,
        reasoning="Homônimo com profissão distinta.",
    )
    assert match.matched_title == "Silvio Santos"
    assert non_match.matched_title is None


@pytest.mark.parametrize("invalid_score", [-0.1, 1.01])
def test_entity_verdict_rejects_out_of_range_confidence(invalid_score: float) -> None:
    with pytest.raises(ValueError, match="confidence_score"):
        EntityVerdict(
            is_match=False,
            matched_title=None,
            confidence_score=invalid_score,
            reasoning="Invalid confidence.",
        )


def test_entity_verdict_rejects_non_match_with_title() -> None:
    with pytest.raises(ValueError, match="matched_title must be None"):
        EntityVerdict(
            is_match=False,
            matched_title="Roberto Carlos",
            confidence_score=0.8,
            reasoning="Inconsistent verdict.",
        )


def test_entity_verdict_rejects_match_without_title() -> None:
    with pytest.raises(ValueError, match="matched_title must be a non-empty string"):
        EntityVerdict(
            is_match=True,
            matched_title="   ",
            confidence_score=0.8,
            reasoning="Missing title.",
        )
