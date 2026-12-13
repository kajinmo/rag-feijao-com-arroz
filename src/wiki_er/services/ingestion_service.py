"""Bronze -> Silver ingestion use case orchestrated via Dependency Injection."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from wiki_er.domain.models import WikiArticle
from wiki_er.domain.wiki_rules import is_main_article, is_person_article
from wiki_er.ports.article_store import ArticleRepositoryPort
from wiki_er.ports.wiki_source import WikiSourcePort, WikitextCleanerPort

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestionSummary:
    """Execution statistics returned after Bronze -> Silver ingestion completes."""

    scanned_pages: int
    saved_articles: int
    required_found: tuple[str, ...]
    required_missing: tuple[str, ...]


class IngestionService:
    """Orchestrate streaming biography extraction, cleaning, and Silver persistence.

    This service has zero knowledge of XML, bz2, mwparserfromhell, or Parquet;
    it depends solely on domain rules and injected port protocols.
    """

    def __init__(
        self,
        wiki_source: WikiSourcePort,
        cleaner: WikitextCleanerPort,
        article_repo: ArticleRepositoryPort,
    ) -> None:
        self._wiki_source = wiki_source
        self._cleaner = cleaner
        self._article_repo = article_repo

    def run(
        self,
        limit: int = 500,
        required_titles: set[str] | None = None,
        min_clean_chars: int = 100,
    ) -> IngestionSummary:
        """Collect up to `limit` regular biographies plus all `required_titles` and save them."""
        if limit < 0:
            raise ValueError("limit must be non-negative.")

        required = set(required_titles or set())
        logger.info(
            "Starting Bronze -> Silver ingestion (limit=%d, required_titles=%d)",
            limit,
            len(required),
        )
        articles: list[WikiArticle] = []
        collected_page_ids: set[int] = set()
        collected_titles: set[str] = set()
        scanned_pages = 0
        regular_count = 0

        # Phase A: Stream pages sequentially until we reach `limit` regular biographies.
        if limit > 0:
            for page in self._wiki_source.iter_pages():
                scanned_pages += 1

                if not is_main_article(page.namespace, page.is_redirect):
                    continue

                is_required = page.title in required
                if not is_required and not is_person_article(page.wikitext):
                    continue

                clean_text = self._cleaner.clean(page.wikitext)
                if len(clean_text) < min_clean_chars:
                    continue

                articles.append(
                    WikiArticle(
                        page_id=page.page_id,
                        title=page.title,
                        clean_text=clean_text,
                        is_required_test_case=is_required,
                    )
                )
                collected_page_ids.add(page.page_id)
                collected_titles.add(page.title)

                if not is_required:
                    regular_count += 1

                if regular_count >= limit:
                    break

        # Phase B: Fetch any required test titles that did not appear in Phase A.
        missing_before_fetch = required - collected_titles
        if missing_before_fetch:
            for page in self._wiki_source.fetch_pages_by_titles(missing_before_fetch):
                if page.page_id in collected_page_ids:
                    continue
                if not is_main_article(page.namespace, page.is_redirect):
                    continue

                clean_text = self._cleaner.clean(page.wikitext)
                if len(clean_text) < min_clean_chars:
                    continue

                articles.append(
                    WikiArticle(
                        page_id=page.page_id,
                        title=page.title,
                        clean_text=clean_text,
                        is_required_test_case=True,
                    )
                )
                collected_page_ids.add(page.page_id)
                collected_titles.add(page.title)

        self._article_repo.save(articles)

        required_found = tuple(sorted(required & collected_titles))
        required_missing = tuple(sorted(required - collected_titles))
        logger.info(
            "Completed ingestion: scanned=%d saved=%d required_found=%d/%d",
            scanned_pages,
            len(articles),
            len(required_found),
            len(required),
        )
        if required_missing:
            logger.warning("Missing required titles: %s", ", ".join(required_missing))
        return IngestionSummary(
            scanned_pages=scanned_pages,
            saved_articles=len(articles),
            required_found=required_found,
            required_missing=required_missing,
        )
