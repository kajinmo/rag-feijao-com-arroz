"""Pure domain rules for evaluating Entity Resolution verdicts against ground truth."""

from __future__ import annotations

from wiki_er.domain.models import EntityVerdict, MatchOutcome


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
