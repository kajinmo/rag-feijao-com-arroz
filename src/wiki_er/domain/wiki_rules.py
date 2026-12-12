"""Pure domain rules for identifying and pre-cleaning Portuguese Wikipedia biographies.

These rules filter out non-biography pages (cities, movies, redirects, admin
namespaces) and strip trailing noise sections (References, External links)
before Wikitext parsing and chunking.
"""

from __future__ import annotations

import re

# Category and infobox markers that strongly indicate a Portuguese Wikipedia
# article is a biography of a person (rather than a city, movie, or company).
PERSON_MARKERS: tuple[str, ...] = (
    "[[categoria:nascidos em ",
    "[[categoria:pessoas vivas]]",
    "[[categoria:mortos em ",
    "{{info/biografia",
    "{{info/político",
    "{{info/futebolista",
    "{{info/música/artista",
    "{{info/ator",
    "{{info/desportista",
    "{{info/automobilista",
    "{{info/empresário",
)

# Matches trailing noise sections (References, External links, See also, etc.).
# Everything from the first matched heading onward is discarded to avoid
# polluting chunks and embeddings with citations and link lists.
NOISE_SECTION_PATTERN = re.compile(
    r"^={2,3}\s*("
    r"referências|ligações externas|ver também|bibliografia|"
    r"notas|notas e referências|fontes|leitura adicional"
    r")\s*={2,3}\s*$",
    flags=re.IGNORECASE | re.MULTILINE,
)

# Matches residual category/file lines that occasionally survive Wikitext stripping.
RESIDUAL_LINE_PATTERN = re.compile(
    r"^\s*(categoria|ficheiro|arquivo|imagem|file|image):.*$",
    flags=re.IGNORECASE | re.MULTILINE,
)
MULTIPLE_NEWLINES_PATTERN = re.compile(r"\n{3,}")
MULTIPLE_SPACES_PATTERN = re.compile(r"[ \t]{2,}")


def is_main_article(namespace: str, is_redirect: bool) -> bool:
    """Return True if a Wikipedia page belongs to main namespace (`0`) and is not a redirect."""
    return namespace == "0" and not is_redirect


def is_person_article(wikitext: str) -> bool:
    """Return True if raw Wikitext matches Portuguese Wikipedia biography criteria."""
    lowered = wikitext.lower()
    return any(marker in lowered for marker in PERSON_MARKERS)


def strip_noise_sections(raw_wikitext: str) -> str:
    """Remove trailing reference/bibliography sections from raw Wikitext."""
    noise_match = NOISE_SECTION_PATTERN.search(raw_wikitext)
    if noise_match is None:
        return raw_wikitext
    return raw_wikitext[: noise_match.start()]


def normalize_plain_text(text: str) -> str:
    """Remove residual category/file lines and collapse redundant whitespace."""
    cleaned = RESIDUAL_LINE_PATTERN.sub("", text)
    cleaned = MULTIPLE_SPACES_PATTERN.sub(" ", cleaned)
    cleaned = MULTIPLE_NEWLINES_PATTERN.sub("\n\n", cleaned)
    return cleaned.strip()
