"""Unit tests for pure Wikipedia biography filtering and pre-cleaning rules."""

from __future__ import annotations

import pytest

from wiki_er.domain.wiki_rules import (
    is_main_article,
    is_person_article,
    normalize_plain_text,
    strip_noise_sections,
)


def test_is_main_article_accepts_namespace_zero_without_redirect() -> None:
    assert is_main_article(namespace="0", is_redirect=False) is True
    assert is_main_article(namespace="0", is_redirect=True) is False
    assert is_main_article(namespace="14", is_redirect=False) is False


@pytest.mark.parametrize(
    "wikitext",
    [
        "Texto biográfico. [[Categoria:Nascidos em 1960]]",
        "{{Info/Biografia\n| nome = Fernanda Montenegro\n}}",
        "Atriz brasileira. [[Categoria:Pessoas vivas]]",
        "{{INFO/FUTEBOLISTA | nome = Roberto Carlos }}",
    ],
)
def test_is_person_article_detects_biography_markers_case_insensitively(wikitext: str) -> None:
    assert is_person_article(wikitext) is True


def test_is_person_article_rejects_non_biography_articles() -> None:
    city_wikitext = "Curitiba é um município brasileiro. [[Categoria:Capitais do Brasil]]"
    assert is_person_article(city_wikitext) is False


def test_strip_noise_sections_cuts_from_first_reference_heading() -> None:
    raw = (
        "Ayrton Senna foi um piloto brasileiro.\n\n"
        "== Carreira ==\n"
        "Venceu três títulos mundiais.\n\n"
        "== Referências ==\n"
        "* Fonte 1\n\n"
        "== Ligações externas ==\n"
        "* https://example.com\n"
    )
    cleaned = strip_noise_sections(raw)
    assert "Venceu três títulos mundiais." in cleaned
    assert "Fonte 1" not in cleaned
    assert "https://example.com" not in cleaned


def test_strip_noise_sections_returns_original_when_no_noise_heading_exists() -> None:
    raw = "Texto curto sem seções finais."
    assert strip_noise_sections(raw) == raw


def test_normalize_plain_text_removes_residual_lines_and_extra_whitespace() -> None:
    messy = (
        "Primeiro parágrafo   com   espaços.\n\n\n\n"
        "Categoria:Nascidos em 1960\n"
        "Ficheiro:Foto.jpg\n"
        "Segundo parágrafo."
    )
    result = normalize_plain_text(messy)
    assert result == "Primeiro parágrafo com espaços.\n\nSegundo parágrafo."
