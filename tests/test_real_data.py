"""Checks against the real dataset. Skipped automatically when data/ is empty (e.g. in CI)."""

import hashlib

import pytest
from conftest import DATA_DIR

from gizirag.data import load_dataset
from gizirag.pipeline import keyword_occurrence
from gizirag.preprocessing import Preprocessor
from gizirag.retrieval.bm25 import BM25Index

DATASET = DATA_DIR / "dataset.json"
pytestmark = pytest.mark.skipif(not DATASET.exists(), reason="dataset not available")

# Document and keys of the manual calculation (Tabel 4.3 and 4.5).
# The document is identified by a SHA-1 prefix of its name, so no report title is stored here.
MANUAL_DOC_SHA1 = "6d1f133c370f"
MANUAL_KEYS = {"P1": (16, 0), "P2": (8, 1), "P3": (16, 2), "P4": (17, 1)}


def _sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def test_manual_bm25_calculation_on_real_chunks():
    items = [it for it in load_dataset(DATASET) if _sha1(it.doc_id) == MANUAL_DOC_SHA1]
    context = {(it.page, it.chunk_index): it.context for it in items}
    prep = Preprocessor()
    tokens = [prep(context[key]) for key in MANUAL_KEYS.values()]
    assert [len(t) for t in tokens] == [107, 39, 43, 97]
    scores = BM25Index(tokens).score(prep("Apa tujuan diet pada pasien ini?"), range(4))
    assert scores[2] == pytest.approx(4.1001, abs=1e-4)


def test_keyword_occurrence_matches_tabel_4_2():
    occurrence = keyword_occurrence(load_dataset(DATASET))
    expected = {
        "tujuan_diet": 0.913,
        "skrining": 0.852,
        "status_gizi": 0.812,
        "prinsip_diet": 0.714,
        "diagnosis_pes": 0.609,
        "biokimia": 0.417,
        "syarat_diet": 0.397,
        "pedoman_diet": 0.095,
    }
    for qtype, share in expected.items():
        assert occurrence[qtype] == pytest.approx(share, abs=0.001)
