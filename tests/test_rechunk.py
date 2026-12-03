"""Re-chunking for the chunking sensitivity analysis (R8). Synthetic text only."""

from itertools import combinations

import numpy as np
import pytest
from conftest import make_corpus

from gizirag.chunking_analysis import (
    coverage_at_budget,
    random_recall_any_at_k,
    random_reciprocal_rank_any,
)
from gizirag.metrics.retrieval import random_recall_at_k, random_reciprocal_rank
from gizirag.rechunk import (
    cut_document,
    find_overlap,
    is_heading,
    map_gold,
    rebuild_documents,
    structure_corpus,
)


def _split_with_overlap(text: str, size: int, overlap: int) -> list[str]:
    pieces, start = [], 0
    while start < len(text):
        pieces.append(text[start : start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return pieces


def test_find_overlap():
    assert find_overlap("abc def ghij klm", "ghij klm nop", min_overlap=3) == 8
    assert find_overlap("abc", "xyz", min_overlap=1) == 0


def test_rebuild_removes_overlap_and_keeps_every_chunk():
    page_one = "Riwayat pasien singkat.\nSyarat Diet:\n1. Energi cukup\n2. Protein tinggi\n" * 3
    page_two = "Monitoring dan evaluasi asupan harian."
    pieces = _split_with_overlap(page_one, 60, 20)
    rows = [(1, i, p) for i, p in enumerate(pieces)] + [(2, 0, page_two)]
    corpus = make_corpus({"laporan": rows})
    documents, report = rebuild_documents(corpus, min_overlap=10)
    doc = documents["laporan"]
    assert doc.text == page_one + "\n" + page_two
    assert report["joined_by_overlap"] == report["same_page_boundaries"] == len(pieces) - 1
    for chunk in corpus.chunks:
        start, end = doc.spans[chunk.chunk_id]
        assert doc.text[start:end] == chunk.text
    assert doc.page_at(doc.text.index("Monitoring")) == 2


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("Syarat Diet:", True),
        ("TUJUAN DIET", True),
        ("2. Prinsip Diet", True),
        ("Pasien mendapat diet lunak sesuai kebutuhan.", False),
        ("protein 1,2 g/kgBB,", False),
        ("", False),
    ],
)
def test_heading_detection_uses_layout_only(line, expected):
    assert is_heading(line) is expected


def test_cut_keeps_heading_with_its_text_and_respects_size():
    body = "Kalimat isi laporan yang cukup panjang untuk mengisi potongan.\n"
    text = body * 6 + "Syarat Diet:\n" + "1. Energi cukup sesuai kebutuhan pasien.\n" * 4
    spans = cut_document(text, max_chars=300, min_fill=0.3)
    pieces = [text[a:b] for a, b in spans]
    assert all(len(p) <= 300 for p in pieces)
    assert not any(p.rstrip().endswith("Syarat Diet:") for p in pieces)
    holder = next(p for p in pieces if "Syarat Diet:" in p)
    assert "1. Energi" in holder
    # every non-blank line appears in exactly one piece (no overlap, nothing lost)
    lines = [ln for ln in text.split("\n") if ln.strip()]
    assert sum(p.count("\n") + 1 for p in pieces) == len(lines)


def test_cut_splits_an_overlong_line_at_sentences():
    text = "Kalimat pertama cukup panjang. " * 20
    spans = cut_document(text.strip(), max_chars=100, min_fill=0.3)
    assert all(b - a <= 100 for a, b in spans)
    assert "".join(text.strip()[a:b] for a, b in spans).replace(" ", "") == text.replace(" ", "")


def test_structure_corpus_assigns_unique_keys():
    rows = [(1, 0, "Judul:\n" + "isi baris laporan.\n" * 30), (2, 0, "TUJUAN DIET\nisi tujuan.")]
    documents, _ = rebuild_documents(make_corpus({"laporan": rows}))
    corpus, spans = structure_corpus(documents, max_chars=120, min_fill=0.3)
    assert len(corpus.by_key) == len(corpus)
    assert [c.text for c in corpus.chunks] == [
        documents["laporan"].text[a:b] for a, b in spans["laporan"]
    ]


def test_map_gold_rules():
    new_spans = [(0, 100), (100, 200), (200, 300)]
    assert map_gold((90, 260), new_spans) == [1, 2]  # covers 100 and 60 of 170 characters
    assert map_gold((150, 160), new_spans) == [1]
    assert map_gold((90, 260), new_spans, min_share=0.5) == [1]  # 100 of 170 >= 0.5
    assert map_gold((95, 150), new_spans, min_share=0.95) == [1]  # none reaches: largest overlap


def test_multi_gold_random_baselines_match_enumeration():
    n, g = 7, 2
    orders = list(combinations(range(n), g))  # positions of the gold chunks, all equally likely
    first = np.array([min(o) + 1 for o in orders])
    assert random_reciprocal_rank_any(n, g) == pytest.approx(np.mean(1 / first))
    for k in (1, 3, 5):
        assert random_recall_any_at_k(k, n, g) == pytest.approx(np.mean(first <= k))
    assert random_reciprocal_rank_any(109, 1) == pytest.approx(random_reciprocal_rank(109))
    assert random_recall_any_at_k(3, 109, 1) == pytest.approx(random_recall_at_k(3, 109))


def test_coverage_at_budget_truncates_the_last_chunk():
    ranked = [["a", "b"], ["c", "d", "e"]]
    assert coverage_at_budget(["a", "d"], ranked, 3) == 0.5
    assert coverage_at_budget(["a", "d"], ranked, 4) == 1.0


def test_chunking_table_uses_first_gold_and_budget():
    from types import SimpleNamespace

    from gizirag.chunking_analysis import ChunkingView, chunking_table
    from gizirag.data import QAItem
    from gizirag.preprocessing import Preprocessor

    corpus = make_corpus(
        {"d": [(1, 0, "alpha beta"), (1, 1, "gamma delta"), (1, 2, "tujuan diet")]}
    )
    pre = Preprocessor(stopwords=frozenset())
    view = ChunkingView("structure", corpus, [pre(c.text) for c in corpus.chunks], {7: [1, 2]})

    class FakeRetriever:
        def score_document(self, doc_id, question):
            return [0, 1, 2], np.array([3.0, 2.0, 1.0])  # gold chunks at ranks 2 and 3

    item = QAItem(7, "d", 1, 2, "Apa tujuan diet?", "tujuan diet", "ctx", "tujuan_diet")
    ws = SimpleNamespace(items=[item], preprocessor=pre, cfg=SimpleNamespace(seed=42))
    row = chunking_table(ws, view, "bm25", FakeRetriever()).iloc[0]
    assert row["first_gold_rank"] == 2 and row["rr"] == pytest.approx(0.5)
    assert row["n_gold"] == 2 and row["recall@1"] == 0 and row["recall@3"] == 1
    assert row["random_rr"] == pytest.approx(random_reciprocal_rank_any(3, 2))
    assert row["coverage@75tok"] == pytest.approx(1.0)
