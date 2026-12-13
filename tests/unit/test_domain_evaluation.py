"""Unit tests for verdict evaluation against ground truth."""

from __future__ import annotations

import pytest

from wiki_er.domain.evaluation import classify_outcome, compute_metrics
from wiki_er.domain.models import (
    EntityVerdict,
    MatchOutcome,
    ResolutionResult,
    SubjectRecord,
)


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


def _make_result(outcome: MatchOutcome, idx: int = 1) -> ResolutionResult:
    subject = SubjectRecord(
        record_id=f"CUST-{idx:03d}",
        full_name=f"Person {idx}",
        cpf="000.000.000-00",
        context="Context",
        expected_wiki_title="" if outcome in (MatchOutcome.TN, MatchOutcome.FP) else f"Title {idx}",
    )
    is_match = outcome in (MatchOutcome.TP, MatchOutcome.FP, MatchOutcome.WRONG_ENTITY)
    verdict = EntityVerdict(
        is_match=is_match,
        matched_title=f"Matched {idx}" if is_match else None,
        confidence_score=0.95,
        reasoning="Test reasoning.",
    )
    return ResolutionResult(
        subject=subject,
        retrieved_chunks=(),
        verdict=verdict,
        outcome=outcome,
    )


def test_compute_metrics_handles_perfect_batch() -> None:
    results = [
        _make_result(MatchOutcome.TP, 1),
        _make_result(MatchOutcome.TP, 2),
        _make_result(MatchOutcome.TN, 3),
    ]
    metrics = compute_metrics(results)

    assert metrics.total == 3
    assert metrics.tp == 2
    assert metrics.tn == 1
    assert metrics.fp == 0
    assert metrics.fn == 0
    assert metrics.wrong_entity == 0
    assert metrics.accuracy == pytest.approx(1.0)
    assert metrics.precision == pytest.approx(1.0)
    assert metrics.recall == pytest.approx(1.0)
    assert metrics.f1_score == pytest.approx(1.0)
    assert metrics.fpr == pytest.approx(0.0)


def test_compute_metrics_penalizes_fp_fn_and_wrong_entity_correctly() -> None:
    # 2 TP, 1 TN, 1 FP, 1 FN, 1 WRONG_ENTITY -> total = 6
    results = [
        _make_result(MatchOutcome.TP, 1),
        _make_result(MatchOutcome.TP, 2),
        _make_result(MatchOutcome.TN, 3),
        _make_result(MatchOutcome.FP, 4),
        _make_result(MatchOutcome.FN, 5),
        _make_result(MatchOutcome.WRONG_ENTITY, 6),
    ]
    metrics = compute_metrics(results)

    # Accuracy = (2 + 1) / 6 = 0.5
    # Precision = 2 / (2 + 1 + 1) = 0.5
    # Recall = 2 / (2 + 1 + 1) = 0.5
    # F1 = 0.5
    # FPR = 1 / (1 + 1) = 0.5
    assert metrics.accuracy == pytest.approx(0.5)
    assert metrics.precision == pytest.approx(0.5)
    assert metrics.recall == pytest.approx(0.5)
    assert metrics.f1_score == pytest.approx(0.5)
    assert metrics.fpr == pytest.approx(0.5)


def test_compute_metrics_handles_empty_results_without_zero_division() -> None:
    metrics = compute_metrics([])
    assert metrics.total == 0
    assert metrics.accuracy == 0.0
    assert metrics.precision == 0.0
    assert metrics.recall == 0.0
    assert metrics.f1_score == 0.0
    assert metrics.fpr == 0.0
