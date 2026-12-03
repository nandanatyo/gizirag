"""Gold-chunk assignment from the dataset key (Subbab 4.3.2, Gambar 4.2).

The gold chunk of a question is the corpus chunk whose (document, page, chunk_index)
equals the key stored in the dataset. No question, answer or keyword is used, so the
assignment cannot favour lexical matching. The dataset context is only used to check
that the key points at the expected text.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher

from .data import Corpus, QAItem

IDENTICAL = "identical"
TEXT_DIFFERS = "text_differs"
KEY_MISSING = "key_missing"


@dataclass(frozen=True)
class GoldAssignment:
    qid: int
    chunk_id: int | None
    status: str
    similarity: float | None


def squash_whitespace(text: str) -> str:
    return " ".join(text.split())


def assign_gold(items: list[QAItem], corpus: Corpus) -> dict[int, GoldAssignment]:
    result: dict[int, GoldAssignment] = {}
    for item in items:
        chunk_id = corpus.by_key.get(item.gold_key)
        if chunk_id is None:
            result[item.qid] = GoldAssignment(item.qid, None, KEY_MISSING, None)
            continue
        chunk_text = squash_whitespace(corpus.chunks[chunk_id].text)
        context = squash_whitespace(item.context)
        if chunk_text == context:
            result[item.qid] = GoldAssignment(item.qid, chunk_id, IDENTICAL, 1.0)
        else:
            ratio = SequenceMatcher(None, chunk_text, context, autojunk=False).ratio()
            result[item.qid] = GoldAssignment(item.qid, chunk_id, TEXT_DIFFERS, round(ratio, 4))
    return result


def summarize(assignments: dict[int, GoldAssignment]) -> dict[str, int]:
    return dict(Counter(a.status for a in assignments.values()))
