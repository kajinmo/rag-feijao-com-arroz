"""Port for persisting and loading cleaned Silver Wikipedia biographies."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from wiki_er.domain.models import WikiArticle


class ArticleRepositoryPort(Protocol):
    """Contract for storing and retrieving cleaned Silver biography articles."""

    def save(self, articles: Sequence[WikiArticle]) -> None:
        """Persist a collection of cleaned Wikipedia articles."""
        ...

    def load_all(self) -> list[WikiArticle]:
        """Load all persisted Wikipedia articles from storage."""
        ...
