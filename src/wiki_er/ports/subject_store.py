"""Port for loading internal KYC/Entity Resolution subject records."""

from __future__ import annotations

from typing import Protocol

from wiki_er.domain.models import SubjectRecord


class SubjectRepositoryPort(Protocol):
    """Contract for reading the internal base of subjects to resolve."""

    def load_all(self) -> list[SubjectRecord]:
        """Return all subject records to be evaluated."""
        ...
