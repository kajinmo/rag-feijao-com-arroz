"""Unit tests for IngestionService using in-memory Fakes."""

from __future__ import annotations

import pytest

from tests.fakes import FakeArticleRepository, FakeWikiSource, FakeWikitextCleaner
from wiki_er.domain.models import RawWikiPage
from wiki_er.services.ingestion_service import IngestionService


def _bio_text(name: str, extra: str = "") -> str:
    return (
        f"{name} é uma personalidade brasileira amplamente conhecida por sua trajetória pública "
        f"e contribuições relevantes na área de atuação. {extra}\n"
        "[[Categoria:Nascidos em 1960]]\n"
        "== Referências ==\n* Fonte externa irrelevante"
    )


def test_ingestion_service_filters_non_people_and_respects_limit() -> None:
    stream_pages = [
        # Should be skipped: non-main namespace
        RawWikiPage(1, "Categoria:Pessoas", "14", False, _bio_text("Admin")),
        # Should be skipped: redirect
        RawWikiPage(2, "Luiza Helena Trajano", "0", True, "#REDIRECIONAMENTO [[Luiza Trajano]]"),
        # Should be skipped: city (no biography marker)
        RawWikiPage(3, "Curitiba", "0", False, "Curitiba é a capital do estado do Paraná no Brasil." * 4),
        # Should be kept (regular #1)
        RawWikiPage(4, "Ayrton Senna", "0", False, _bio_text("Ayrton Senna")),
        # Should be kept (regular #2)
        RawWikiPage(5, "Fernanda Montenegro", "0", False, _bio_text("Fernanda Montenegro")),
        # Should NOT be read because limit=2 was already reached
        RawWikiPage(6, "Terceira Pessoa", "0", False, _bio_text("Terceira Pessoa")),
    ]
    source = FakeWikiSource(stream_pages=stream_pages)
    cleaner = FakeWikitextCleaner()
    repo = FakeArticleRepository()

    service = IngestionService(wiki_source=source, cleaner=cleaner, article_repo=repo)
    summary = service.run(limit=2, min_clean_chars=50)

    assert summary.scanned_pages == 5
    assert summary.saved_articles == 2
    assert [a.title for a in repo.articles] == ["Ayrton Senna", "Fernanda Montenegro"]
    assert all("Fonte externa irrelevante" not in a.clean_text for a in repo.articles)


def test_ingestion_service_fetches_only_missing_required_titles_in_phase_b() -> None:
    stream_pages = [
        RawWikiPage(10, "Ayrton Senna", "0", False, _bio_text("Ayrton Senna")),
        RawWikiPage(11, "Pessoa Comum", "0", False, _bio_text("Pessoa Comum")),
    ]
    indexed_pages = [
        RawWikiPage(20, "Silvio Santos", "0", False, _bio_text("Silvio Santos", "Senor Abravanel.")),
    ]
    source = FakeWikiSource(stream_pages=stream_pages, indexed_pages=indexed_pages)
    repo = FakeArticleRepository()

    service = IngestionService(
        wiki_source=source,
        cleaner=FakeWikitextCleaner(),
        article_repo=repo,
    )
    summary = service.run(
        limit=1,
        required_titles={"Ayrton Senna", "Silvio Santos", "Titulo Inexistente"},
        min_clean_chars=50,
    )

    # Phase B must only request titles not already found in Phase A.
    assert source.fetched_title_requests == [{"Silvio Santos", "Titulo Inexistente"}]
    assert summary.required_found == ("Ayrton Senna", "Silvio Santos")
    assert summary.required_missing == ("Titulo Inexistente",)
    assert {a.title for a in repo.articles} == {"Ayrton Senna", "Pessoa Comum", "Silvio Santos"}


def test_ingestion_service_rejects_negative_limit() -> None:
    service = IngestionService(
        wiki_source=FakeWikiSource(),
        cleaner=FakeWikitextCleaner(),
        article_repo=FakeArticleRepository(),
    )
    with pytest.raises(ValueError, match="limit"):
        service.run(limit=-1)
