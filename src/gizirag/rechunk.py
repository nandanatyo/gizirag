"""Structure-aware re-chunking for the chunking sensitivity analysis (R8).

The released corpus was cut page by page into pieces of at most 1000 characters with a
200-character overlap, without regard to sentences or section headings. To test whether
the sparse versus dense comparison depends on that choice, this module

1. rebuilds the text of every report from its chunks by removing the overlap,
2. cuts the text again at line boundaries, preferring a cut right before a heading and
   otherwise after the end of a sentence, never leaving a heading at the end of a chunk
   and never cutting at a page break only because the page ends, and
3. maps the gold chunk of every question onto the new chunks by character overlap.

Headings are recognised from the layout of a line only (short, no closing punctuation,
and ending with a colon, written in capitals, or numbered), never from the words of the
eight questions, so the new cut does not favour a lexical retriever.
"""

from __future__ import annotations

import bisect
import re
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from .data import Chunk, Corpus

_NUMBERED = re.compile(r"^(?:\d+(?:\.\d+)*|[A-Za-z]|[IVXLC]+)[.)]\s+\S")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_CLOSING = (".", ",", ";")


# --------------------------------------------------------------------------- rebuilding
@dataclass
class DocumentText:
    doc_id: str
    text: str
    spans: dict[int, tuple[int, int]]  # original chunk id -> (start, end) in ``text``
    page_offsets: list[int]  # start offset of every page, ascending
    pages: list[int]  # page number belonging to each offset

    def page_at(self, offset: int) -> int:
        return self.pages[max(0, bisect.bisect_right(self.page_offsets, offset) - 1)]


def find_overlap(left: str, right: str, max_overlap: int = 400, min_overlap: int = 10) -> int:
    """Length of the longest suffix of ``left`` that is also a prefix of ``right``."""
    for n in range(min(len(left), len(right), max_overlap), min_overlap - 1, -1):
        if left.endswith(right[:n]):
            return n
    return 0


def rebuild_documents(
    corpus: Corpus, max_overlap: int = 400, min_overlap: int = 10
) -> tuple[dict[str, DocumentText], dict[str, float]]:
    """Rebuild the text of every report; returns the texts and a short report.

    Within a page, consecutive chunks are joined after removing the overlap they share.
    When no overlap is found the chunks are joined with a line break. Pages are joined
    with a line break.
    """
    documents: dict[str, DocumentText] = {}
    boundaries = joined_by_overlap = 0
    overlaps: list[int] = []
    for doc_id, ids in corpus.by_doc.items():
        chunks = sorted((corpus.chunks[i] for i in ids), key=lambda c: (c.page, c.index))
        text = ""
        spans: dict[int, tuple[int, int]] = {}
        offsets: list[int] = []
        pages: list[int] = []
        previous: Chunk | None = None
        for chunk in chunks:
            if previous is None or chunk.page != previous.page:
                if text:
                    text += "\n"
                offsets.append(len(text))
                pages.append(chunk.page)
                spans[chunk.chunk_id] = (len(text), len(text) + len(chunk.text))
                text += chunk.text
            else:
                boundaries += 1
                overlap = find_overlap(previous.text, chunk.text, max_overlap, min_overlap)
                if overlap:
                    joined_by_overlap += 1
                    overlaps.append(overlap)
                    start = len(text) - overlap
                    text += chunk.text[overlap:]
                else:
                    text += "\n"
                    start = len(text)
                    text += chunk.text
                spans[chunk.chunk_id] = (start, start + len(chunk.text))
            previous = chunk
        documents[doc_id] = DocumentText(doc_id, text, spans, offsets, pages)
    report = {
        "documents": len(documents),
        "same_page_boundaries": boundaries,
        "joined_by_overlap": joined_by_overlap,
        "share_joined_by_overlap": round(joined_by_overlap / boundaries, 4) if boundaries else 0.0,
        "median_overlap_chars": float(statistics.median(overlaps)) if overlaps else 0.0,
    }
    return documents, report


# --------------------------------------------------------------------------- cutting
@dataclass(frozen=True)
class Unit:
    start: int
    end: int
    heading: bool
    sentence_end: bool


def is_heading(line: str) -> bool:
    """Layout-based heading test: a short line without closing punctuation that ends
    with a colon, is written in capitals, or starts with a list number or letter."""
    s = line.strip()
    if not s or len(s) > 60 or len(s.split()) > 8:
        return False
    if s.endswith(":"):
        return True
    if s.endswith(_CLOSING):
        return False
    letters = [c for c in s if c.isalpha()]
    if len(letters) >= 3 and all(c.isupper() for c in letters):
        return True
    return bool(_NUMBERED.match(s))


def _units(text: str, max_chars: int) -> list[Unit]:
    """Lines of the text; a line longer than ``max_chars`` is split into sentences and,
    if still too long, at spaces."""
    units: list[Unit] = []
    position = 0
    for line in text.split("\n"):
        start, end = position, position + len(line)
        position = end + 1
        stripped = line.strip()
        if not stripped:
            continue
        start += len(line) - len(line.lstrip())
        end -= len(line) - len(line.rstrip())
        if end - start <= max_chars:
            units.append(
                Unit(start, end, is_heading(stripped), stripped.endswith((".", "!", "?", ":")))
            )
            continue
        pieces = [start]
        for match in _SENTENCE_END.finditer(text, start, end):
            pieces.append(match.end())
        pieces.append(end)
        for a, b in zip(pieces, pieces[1:], strict=False):
            while b - a > max_chars:
                cut = text.rfind(" ", a, a + max_chars)
                cut = cut if cut > a else a + max_chars
                units.append(Unit(a, cut, False, False))
                a = cut + 1 if text[cut : cut + 1] == " " else cut
            if b > a:
                piece = text[a:b].rstrip()
                units.append(Unit(a, a + len(piece), False, piece.endswith((".", "!", "?"))))
    return units


def _best_cut(current: list[Unit], max_chars: int, min_fill: float) -> int:
    """Index j at which to end the chunk ``current[:j]``.

    Candidates leave a chunk of at least ``min_fill * max_chars`` characters and never
    end with a heading. Preference: right before a heading, then after a sentence end,
    then any line boundary; among equals the fullest chunk wins.
    """
    first = current[0].start
    best, best_key = len(current), (-1, -1)
    for j in range(1, len(current)):
        length = current[j - 1].end - first
        if length > max_chars or current[j - 1].heading:
            continue
        if length < min_fill * max_chars:
            continue
        priority = 2 if current[j].heading else 1 if current[j - 1].sentence_end else 0
        key = (priority, length)
        if key > best_key:
            best, best_key = j, key
    if best_key == (-1, -1):  # no admissible cut: fall back to the last fitting boundary
        best = 1
        for j in range(1, len(current)):
            if current[j - 1].end - first <= max_chars:
                best = j
    return best


def cut_document(text: str, max_chars: int = 1000, min_fill: float = 0.5) -> list[tuple[int, int]]:
    """Cut ``text`` into spans of at most ``max_chars`` characters (no overlap)."""
    spans: list[tuple[int, int]] = []
    current: list[Unit] = []
    for unit in _units(text, max_chars):
        current.append(unit)
        while current[-1].end - current[0].start > max_chars:
            j = _best_cut(current, max_chars, min_fill)
            spans.append((current[0].start, current[j - 1].end))
            current = current[j:]
    if current:
        spans.append((current[0].start, current[-1].end))
    return spans


def structure_corpus(
    documents: dict[str, DocumentText], max_chars: int = 1000, min_fill: float = 0.5
) -> tuple[Corpus, dict[str, list[tuple[int, int]]]]:
    """Cut every report; returns the new corpus and the character span of each new chunk.

    A new chunk takes the page number of its first character, and ``index`` counts the
    chunks that start on that page, so (document, page, index) stays unique.
    """
    chunks: list[Chunk] = []
    spans_by_doc: dict[str, list[tuple[int, int]]] = {}
    for doc_id, doc in documents.items():
        spans = cut_document(doc.text, max_chars, min_fill)
        spans_by_doc[doc_id] = spans
        per_page: dict[int, int] = {}
        for start, end in spans:
            page = doc.page_at(start)
            index = per_page.get(page, 0)
            per_page[page] = index + 1
            chunks.append(Chunk(len(chunks), doc_id, page, index, doc.text[start:end]))
    return Corpus(chunks), spans_by_doc


# --------------------------------------------------------------------------- gold mapping
def map_gold(
    old_span: tuple[int, int], new_spans: Sequence[tuple[int, int]], min_share: float = 0.3
) -> list[int]:
    """Positions of the new chunks that take over the gold role of an old chunk.

    A new chunk is gold when it covers at least ``min_share`` of the old gold chunk. If no
    chunk reaches the share, the new chunk with the largest overlap is used.
    """
    start, end = old_span
    length = max(1, end - start)
    gold = []
    overlaps = []
    for position, (a, b) in enumerate(new_spans):
        overlap = max(0, min(b, end) - max(a, start))
        overlaps.append(overlap)
        if overlap >= min_share * length:
            gold.append(position)
    if not gold:
        gold = [max(range(len(new_spans)), key=overlaps.__getitem__)]
    return gold
