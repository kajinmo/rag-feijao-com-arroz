"""Unit tests for verdict evaluation against ground truth."""

from __future__ import annotations

import pytest

from wiki_er.domain.evaluation import classify_outcome
from wiki_er.domain.models import EntityVerdict, MatchOutcome


@pytest.mark.parametrize(
    ("expected_title", "is_match", "matched_title", "expected_outcome"),
    [
        ("Silvio Santos", True, "Silvio Santos", MatchOutcome.TP),
        ("Silvio Santos", True, "  Silvio Santos  ", MatchOutcome.TP),
        ("Roberto Carlos", True, "Roberto Carlos (futebolista)", MatchOutcome.WRONG_ENTITY),
        ("", False, None, MatchOutcome.TN),
        ("   ", False, None, MatchOutcome.TN),
        ("", True, "Roberto Carlos", MatchOutcome.FP),
        ("Fernanda Montenegro", False, None, MatchOutcome.FN),
    ],
)
def test_classify_outcome_covers_all_evaluation_cases(
    expected_title: str,
    is_match: bool,
    matched_title: str | None,
    expected_outcome: MatchOutcome,
) -> None:
    verdict = EntityVerdict(
        is_match=is_match,
        matched_title=matched_title,
        confidence_score=0.9,
        reasoning="Test verdict.",
    )
    assert classify_outcome(expected_title, verdict) is expected_outcome
