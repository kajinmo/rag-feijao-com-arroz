"""Pure domain rules for evaluating Entity Resolution verdicts against ground truth."""

from __future__ import annotations

from collections.abc import Sequence

from wiki_er.domain.models import (
    EntityVerdict,
    EvaluationMetrics,
    MatchOutcome,
    ResolutionResult,
)


def classify_outcome(expected_title: str, verdict: EntityVerdict) -> MatchOutcome:
    """Classify a judge verdict against ground truth into TP, TN, FP, FN, or WRONG_ENTITY."""
    expected_clean = expected_title.strip()
    expected_is_match = bool(expected_clean)

    if expected_is_match and verdict.is_match:
        matched_clean = (verdict.matched_title or "").strip()
        if matched_clean == expected_clean:
            return MatchOutcome.TP
        return MatchOutcome.WRONG_ENTITY

    if not expected_is_match and not verdict.is_match:
        return MatchOutcome.TN

    if not expected_is_match and verdict.is_match:
        return MatchOutcome.FP

    return MatchOutcome.FN


def _safe_divide(numerator: float, denominator: float) -> float:
    """Return `numerator / denominator`, or `0.0` when `denominator` is zero."""
    if denominator == 0.0:
        return 0.0
    return numerator / denominator


def compute_metrics(results: Sequence[ResolutionResult]) -> EvaluationMetrics:
    """Compute formal Precision, Recall, F1, Accuracy, and FPR over `ResolutionResult`s.

    Entity Resolution semantics for `WRONG_ENTITY`:
    - Linking a known subject to the *wrong* Wikipedia biography is both a false
      predicted match (penalizing Precision) and a missed true match (penalizing Recall).
    - False Positive Rate (FPR) measures how often negative subjects (no Wikipedia
      biography) are falsely matched: `FP / (FP + TN)`.
    """
    counts: dict[MatchOutcome, int] = {outcome: 0 for outcome in MatchOutcome}
    for result in results:
        counts[result.outcome] += 1

    total = len(results)
    tp = counts[MatchOutcome.TP]
    tn = counts[MatchOutcome.TN]
    fp = counts[MatchOutcome.FP]
    fn = counts[MatchOutcome.FN]
    wrong_entity = counts[MatchOutcome.WRONG_ENTITY]

    accuracy = _safe_divide(tp + tn, total)
    precision = _safe_divide(tp, tp + fp + wrong_entity)
    recall = _safe_divide(tp, tp + fn + wrong_entity)
    f1_score = _safe_divide(2.0 * precision * recall, precision + recall)
    fpr = _safe_divide(fp, fp + tn)

    return EvaluationMetrics(
        total=total,
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        wrong_entity=wrong_entity,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1_score=f1_score,
        fpr=fpr,
    )
