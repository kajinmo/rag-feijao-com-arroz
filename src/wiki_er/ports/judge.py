"""Port for the Entity Resolution Judge (e.g., LLM-as-a-Judge)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from wiki_er.domain.models import EntityVerdict, RetrievedChunk, SubjectRecord


class EntityJudgePort(Protocol):
    """Contract for deciding whether a subject matches any retrieved Wikipedia chunk."""

    def judge(
        self,
        subject: SubjectRecord,
        retrieved_chunks: Sequence[RetrievedChunk],
    ) -> EntityVerdict:
        """Evaluate retrieved passages and return a typed EntityVerdict."""
        ...
