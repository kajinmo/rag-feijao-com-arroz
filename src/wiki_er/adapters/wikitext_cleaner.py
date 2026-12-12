"""Concrete Wikitext cleaner adapter backed by `mwparserfromhell`."""

from __future__ import annotations

import mwparserfromhell

from wiki_er.domain.wiki_rules import normalize_plain_text, strip_noise_sections


class MwParserWikitextCleaner:
    """Clean raw Wikitext using domain noise rules + `mwparserfromhell`."""

    def clean(self, raw_wikitext: str) -> str:
        """Remove trailing noise sections, strip Wikitext markup, and normalize prose."""
        # 1. Discard References / External links before parsing to save CPU and avoid vector noise.
        trimmed = strip_noise_sections(raw_wikitext)

        # 2. Parse and strip Wikitext templates, infoboxes, and links ([[Brasil|brasileiro]] -> brasileiro).
        wikicode = mwparserfromhell.parse(trimmed)
        plain_text = wikicode.strip_code(normalize=True, collapse=True)

        # 3. Apply domain post-cleaning to remove residual Category/File lines and extra whitespace.
        return normalize_plain_text(plain_text)
