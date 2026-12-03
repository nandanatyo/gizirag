"""Loading the question-answer dataset and the chunk corpus."""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

from .io import read_json

logger = logging.getLogger(__name__)

# The dataset uses eight fixed question templates. Codes are used in file names and tables.
QUESTION_TYPES: dict[str, str] = {
    "Apa metode skrining status gizi yang direkomendasikan?": "skrining",
    "Bagaimana status gizi pada pasien ini?": "status_gizi",
    "Bagaimana menyusun diagnosis gizi dengan format PES pada pasien ini?": "diagnosis_pes",
    "Bagaimana data biokimia/parameter lab pada pasien (yg abnormal)?": "biokimia",
    "Apa tujuan diet pada pasien ini?": "tujuan_diet",
    "Bagaimana prinsip diet yang tepat sesuai dengan kondisi pasien ini?": "prinsip_diet",
    "Bagaimana syarat diet yang harus dipenuhi dalam pengaturan diet pasien ini?": "syarat_diet",
    "Apa pedoman diet yang digunakan dalam perencanaan diet pasien ini?": "pedoman_diet",
}

ChunkKey = tuple[str, int, int]  # (document id, page number, chunk index on that page)


@dataclass(frozen=True)
class Chunk:
    chunk_id: int  # position in the global corpus
    doc_id: str
    page: int
    index: int  # chunk_index restarts on every page
    text: str

    @property
    def key(self) -> ChunkKey:
        return (self.doc_id, self.page, self.index)


@dataclass(frozen=True)
class QAItem:
    qid: int
    doc_id: str
    page: int
    chunk_index: int
    question: str
    answer: str
    context: str
    qtype: str

    @property
    def gold_key(self) -> ChunkKey:
        return (self.doc_id, self.page, self.chunk_index)


@dataclass
class Corpus:
    chunks: list[Chunk]
    by_doc: dict[str, list[int]] = field(default_factory=dict)
    by_key: dict[ChunkKey, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        by_doc: dict[str, list[int]] = defaultdict(list)
        for chunk in self.chunks:
            by_doc[chunk.doc_id].append(chunk.chunk_id)
            if chunk.key in self.by_key:
                logger.warning("Duplicate chunk key %s", chunk.key)
            self.by_key.setdefault(chunk.key, chunk.chunk_id)
        self.by_doc = dict(by_doc)

    def __len__(self) -> int:
        return len(self.chunks)

    def texts(self) -> list[str]:
        return [c.text for c in self.chunks]

    def doc_chunk_ids(self, doc_id: str) -> list[int]:
        return self.by_doc[doc_id]

    def with_texts(self, texts: list[str]) -> Corpus:
        """Return a copy whose chunk texts are replaced (used after anonymization)."""
        return Corpus([replace(c, text=t) for c, t in zip(self.chunks, texts, strict=True)])


def normalize_name(name: str) -> str:
    """Canonical document name: strip extension, collapse whitespace, case-fold."""
    name = re.sub(r"\.(chunks\.json|pdf)$", "", name.strip(), flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", name).strip().casefold()


def load_corpus(corpus_dir: str | Path) -> Corpus:
    """Load every ``*.json`` chunk file; the document id is taken from ``pdf_name``.

    File names on disk may be shortened (for example to fit Windows path limits),
    so the name stored inside the file is the reliable identifier.
    """
    files = sorted(Path(corpus_dir).glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No chunk files found in {corpus_dir}")
    chunks: list[Chunk] = []
    for path in files:
        for raw in read_json(path):
            chunks.append(
                Chunk(
                    chunk_id=len(chunks),
                    doc_id=normalize_name(raw["pdf_name"]),
                    page=int(raw["page_number"]),
                    index=int(raw["chunk_index"]),
                    text=raw["text"],
                )
            )
    corpus = Corpus(chunks)
    logger.info("Loaded %d chunks from %d documents", len(corpus), len(corpus.by_doc))
    return corpus


def load_dataset(path: str | Path) -> list[QAItem]:
    items = []
    for raw in read_json(path):
        question = raw["question"].strip()
        if question not in QUESTION_TYPES:
            raise ValueError(f"Unknown question template: {question!r}")
        items.append(
            QAItem(
                qid=int(raw["id"]),
                doc_id=normalize_name(raw["file"]),
                page=int(raw["page_number"]),
                chunk_index=int(raw["chunk_index"]),
                question=question,
                answer=raw["answer"]["text"][0],
                context=raw["context"],
                qtype=QUESTION_TYPES[question],
            )
        )
    return items


def resolve_documents(items: list[QAItem], corpus: Corpus) -> tuple[list[QAItem], dict[str, str]]:
    """Map dataset document names onto corpus document names.

    Exact matches are used first. A dataset name that is a unique prefix of a corpus
    name is accepted with a warning (some corpus versions keep a longer file name).
    Returns the items with corpus document ids and the mapping that was applied.
    """
    corpus_docs = set(corpus.by_doc)
    mapping: dict[str, str] = {}
    for name in sorted({it.doc_id for it in items}):
        if name in corpus_docs:
            mapping[name] = name
            continue
        candidates = [d for d in corpus_docs if d.startswith(name)]
        if len(candidates) == 1:
            logger.warning("Matched document by prefix: %r -> %r", name, candidates[0])
            mapping[name] = candidates[0]
        else:
            logger.warning("Document not found in corpus: %r", name)
    resolved = [replace(it, doc_id=mapping[it.doc_id]) for it in items if it.doc_id in mapping]
    return resolved, mapping
