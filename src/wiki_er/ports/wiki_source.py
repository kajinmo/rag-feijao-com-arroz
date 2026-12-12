"""Ports for reading raw Wikipedia pages and cleaning Wikitext markup."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol

from wiki_er.domain.models import RawWikiPage


class WikiSourcePort(Protocol):
    """Contract for any source capable of yielding raw Wikipedia pages."""

    def iter_pages(self) -> Iterator[RawWikiPage]:
        """Stream raw pages lazily one by one (constant memory)."""
        ...

    def fetch_pages_by_titles(self, titles: set[str]) -> list[RawWikiPage]:
        """Fetch specific pages by exact title (e.g., via multistream index seek)."""
        ...


class WikitextCleanerPort(Protocol):
    """Contract for converting raw Wikitext markup into readable plain prose."""

    def clean(self, raw_wikitext: str) -> str:
        """Strip markup, templates, and noise sections from raw Wikitext."""
        ...
