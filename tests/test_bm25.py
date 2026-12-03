"""BM25 must reproduce the manual calculation of Subbab 4.4.3 (Tabel 4.6, Persamaan 4.1-4.3).

The four chunks are rebuilt from their term counts and lengths only (filler tokens make
up the length), which is all that BM25 depends on.
"""

import math

import numpy as np
import pytest

from gizirag.retrieval.bm25 import BM25Index, BM25Params, BM25Retriever


def synthetic_chunk(counts: dict[str, int], length: int, prefix: str) -> list[str]:
    tokens = [term for term, n in counts.items() for _ in range(n)]
    return tokens + [f"{prefix}{i}" for i in range(length - len(tokens))]


@pytest.fixture
def manual_index() -> BM25Index:
    chunks = [
        synthetic_chunk({"pasien": 2}, 107, "p1x"),
        synthetic_chunk({"pasien": 1}, 39, "p2x"),
        synthetic_chunk({"tujuan": 1, "diet": 2, "pasien": 3}, 43, "p3x"),
        synthetic_chunk({}, 97, "p4x"),
    ]
    return BM25Index(chunks, BM25Params(k1=1.5, b=0.75))


def test_statistics_match_manual(manual_index):
    assert manual_index.n == 4
    assert manual_index.avgdl == pytest.approx(71.5)


def test_idf_matches_equations_4_1_and_4_2(manual_index):
    assert manual_index.idf("tujuan") == pytest.approx(1.2040, abs=1e-4)
    assert manual_index.idf("diet") == pytest.approx(1.2040, abs=1e-4)
    assert manual_index.idf("pasien") == pytest.approx(0.3567, abs=1e-4)


def test_scores_match_manual_ranking(manual_index):
    scores = manual_index.score(["tujuan", "diet", "pasien"], range(4))
    assert scores[2] == pytest.approx(4.1001, abs=1e-4)
    assert scores[3] == 0.0
    assert int(np.argmax(scores)) == 2


def test_unknown_term_contributes_nothing(manual_index):
    np.testing.assert_allclose(manual_index.score(["tidakada"], range(4)), np.zeros(4))


def test_idf_is_always_positive():
    index = BM25Index([["a"], ["a"], ["a", "b"]])
    assert index.idf("a") > 0
    assert index.idf("a") == pytest.approx(math.log(0.5 / 3.5 + 1))


def test_retriever_scores_only_the_queried_document(small_corpus):
    from gizirag.preprocessing import Preprocessor

    retriever = BM25Retriever(small_corpus, Preprocessor(), scope="corpus")
    ids, scores = retriever.score_document("laporan b", "Apa tujuan diet pada pasien ini?")
    assert ids == small_corpus.doc_chunk_ids("laporan b")
    assert len(scores) == 2
    assert scores[1] > scores[0]


def test_document_scope_uses_document_statistics(small_corpus):
    from gizirag.preprocessing import Preprocessor

    corpus_scope = BM25Retriever(small_corpus, Preprocessor(), scope="corpus")
    doc_scope = BM25Retriever(small_corpus, Preprocessor(), scope="document")
    _, s_corpus = corpus_scope.score_document("laporan a", "tujuan diet")
    _, s_doc = doc_scope.score_document("laporan a", "tujuan diet")
    assert not np.allclose(s_corpus, s_doc)
    assert int(np.argmax(s_corpus)) == int(np.argmax(s_doc)) == 0
