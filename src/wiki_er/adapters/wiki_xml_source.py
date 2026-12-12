"""Concrete Wikipedia XML source adapter supporting streaming and multistream index seek."""

from __future__ import annotations

import bz2
import xml.etree.ElementTree as ET
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

from wiki_er.domain.models import RawWikiPage


def _local_tag(tag: str) -> str:
    """Strip the XML namespace prefix `{http://...}` from an ElementTree tag."""
    return tag.rsplit("}", 1)[-1]


def _extract_raw_page(page_elem: ET.Element) -> RawWikiPage | None:
    """Parse a `<page>` XML element into a domain `RawWikiPage`."""
    page_id_str: str | None = None
    title: str | None = None
    namespace: str | None = None
    is_redirect = False
    wikitext = ""

    for child in page_elem:
        tag = _local_tag(child.tag)
        if tag == "id" and page_id_str is None:
            page_id_str = child.text
        elif tag == "title":
            title = child.text
        elif tag == "ns":
            namespace = child.text
        elif tag == "redirect":
            is_redirect = True
        elif tag == "revision":
            for rev_child in child:
                if _local_tag(rev_child.tag) == "text" and rev_child.text:
                    wikitext = rev_child.text
                    break

    if not page_id_str or not title or namespace is None:
        return None

    return RawWikiPage(
        page_id=int(page_id_str),
        title=title,
        namespace=namespace,
        is_redirect=is_redirect,
        wikitext=wikitext,
    )


def _find_offsets_in_index(index_path: Path, target_titles: set[str]) -> dict[int, set[str]]:
    """Scan `multistream-index.txt.bz2` and map `byte_offset -> {target_titles}`."""
    # Each line has format `byte_offset:page_id:article_title`.
    # Use `split(":", 2)` because article titles themselves may contain colons.
    offsets_to_titles: dict[int, set[str]] = defaultdict(set)
    remaining = set(target_titles)

    with bz2.open(index_path, mode="rt", encoding="utf-8") as index_file:
        for line in index_file:
            parts = line.rstrip("\n").split(":", 2)
            if len(parts) != 3:
                continue
            offset_str, _page_id, title = parts
            if title in remaining:
                offsets_to_titles[int(offset_str)].add(title)
                remaining.remove(title)
                if not remaining:
                    break

    return offsets_to_titles


def _decompress_single_bz2_block(raw_dump_file: BinaryIO, byte_offset: int) -> bytes:
    """Seek directly to `byte_offset` and decompress one independent bz2 multistream block."""
    raw_dump_file.seek(byte_offset)
    decompressor = bz2.BZ2Decompressor()
    chunks: list[bytes] = []

    while not decompressor.eof:
        compressed_chunk = raw_dump_file.read(65_536)
        if not compressed_chunk:
            break
        chunks.append(decompressor.decompress(compressed_chunk))

    return b"".join(chunks)


class WikiMultistreamXmlSource:
    """Adapter for Wikipedia `.xml.bz2` multistream dumps implementing `WikiSourcePort`.

    Uses constant-memory XML streaming for `iter_pages()`, and O(1) disk `seek()`
    via `multistream-index.txt.bz2` for `fetch_pages_by_titles()` when an index
    file is provided (falling back to sequential scan otherwise).
    """

    def __init__(self, dump_path: Path, index_path: Path | None = None) -> None:
        self._dump_path = dump_path
        self._index_path = index_path

    def _validate_dump_exists(self) -> None:
        if not self._dump_path.exists():
            raise FileNotFoundError(f"Wikipedia dump not found at: {self._dump_path}")

    def iter_pages(self) -> Iterator[RawWikiPage]:
        """Stream `<page>` elements lazily with constant memory (`root.clear()`)."""
        self._validate_dump_exists()

        with bz2.open(self._dump_path, mode="rb") as bz2_stream:
            context = ET.iterparse(bz2_stream, events=("start", "end"))
            _, root = next(context)

            for event, elem in context:
                if event != "end" or _local_tag(elem.tag) != "page":
                    continue

                page = _extract_raw_page(elem)
                # Clear the parsed subtree immediately to keep RAM usage flat.
                root.clear()

                if page is not None:
                    yield page

    def fetch_pages_by_titles(self, titles: set[str]) -> list[RawWikiPage]:
        """Fetch specific pages by title using multistream index seek when available."""
        if not titles:
            return []

        self._validate_dump_exists()

        if self._index_path is not None and self._index_path.exists():
            return self._fetch_via_multistream_index(titles)

        # Fallback: stream sequentially when no multistream index file is provided.
        remaining = set(titles)
        found: list[RawWikiPage] = []
        for page in self.iter_pages():
            if page.title in remaining:
                found.append(page)
                remaining.remove(page.title)
                if not remaining:
                    break
        return found

    def _fetch_via_multistream_index(self, titles: set[str]) -> list[RawWikiPage]:
        assert self._index_path is not None
        offsets_to_titles = _find_offsets_in_index(self._index_path, titles)
        found: list[RawWikiPage] = []

        with self._dump_path.open("rb") as raw_dump:
            for byte_offset in sorted(offsets_to_titles):
                wanted_in_block = offsets_to_titles[byte_offset]
                xml_block = _decompress_single_bz2_block(raw_dump, byte_offset)

                # Multistream blocks contain ~100 `<page>` elements without an outer root tag.
                wrapped_xml = b"<root>" + xml_block + b"</root>"
                block_root = ET.fromstring(wrapped_xml)

                for page_elem in block_root:
                    if _local_tag(page_elem.tag) != "page":
                        continue
                    page = _extract_raw_page(page_elem)
                    if page is not None and page.title in wanted_in_block:
                        found.append(page)

        return found
