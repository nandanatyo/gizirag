import zlib

import numpy as np
import pytest

from gizirag.data import QAItem
from gizirag.generation.prompts import NOT_FOUND, build_prompt
from gizirag.generation.runner import plan_jobs, stratified_subset
from gizirag.judge.llm_judge import build_judge_prompt, parse_verdict


class HashingEncoder:
    """Deterministic stand-in for BGE-M3 so the FAISS logic can be tested offline."""

    model_name = "hashing-test"

    def encode(self, texts, batch_size=32):
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in text.lower().split():
                out[row, zlib.crc32(token.strip(".,:").encode()) % 64] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


def test_dense_scores_every_chunk_of_the_document_only(small_corpus):
    pytest.importorskip("faiss")
    from gizirag.retrieval.dense import DenseRetriever

    retriever = DenseRetriever(small_corpus, HashingEncoder())
    ids, scores = retriever.score_document("laporan a", "tujuan diet makanan")
    assert ids == small_corpus.doc_chunk_ids("laporan a")
    assert np.all(np.isfinite(scores))
    expected = retriever.embeddings[ids] @ retriever.query_vector("tujuan diet makanan")
    np.testing.assert_allclose(scores, expected, rtol=1e-5)


def test_prompt_template():
    prompt = build_prompt("Apa tujuan diet pada pasien ini?", ["potongan satu", "potongan dua"])
    assert prompt.index("potongan satu") < prompt.index("potongan dua")
    assert NOT_FOUND in prompt and prompt.endswith("Jawaban:")
    assert "Konteks:\n\n\nPertanyaan" in build_prompt("q", [])


def test_open_prompt_has_no_context_and_no_decline_instruction():
    from gizirag.generation.prompts import build_open_prompt
    from gizirag.generation.runner import GenerationJob, job_prompt

    prompt = build_open_prompt("Apa tujuan diet pada pasien ini?")
    assert NOT_FOUND not in prompt and "Konteks" not in prompt
    assert prompt.endswith("Pertanyaan: Apa tujuan diet pada pasien ini?\nJawaban:")
    item = QAItem(1, "doc", 1, 0, "Apa tujuan diet pada pasien ini?", "a", "c", "tujuan_diet")
    assert job_prompt(GenerationJob(1, "S0B", 0, 0, ()), {1: item}, None) == prompt


def _items(n_per_type=20):
    types = ["tujuan_diet", "biokimia", "pedoman_diet"]
    return [
        QAItem(i, f"doc{i % 5}", 1, 0, "q", "a", "c", types[i % 3]) for i in range(3 * n_per_type)
    ]


def test_stratified_subset_takes_every_type():
    items = _items()
    subset = stratified_subset(items, 0.10, seed=1)
    assert len(subset) == 6
    assert {items[q].qtype for q in subset} == {
        "tujuan_diet",
        "biokimia",
        "pedoman_diet",
    }
    assert subset == stratified_subset(items, 0.10, seed=1)


def test_job_plan_matches_design():
    items = _items()
    ranked = {it.qid: [100 + j for j in range(10)] for it in items}
    subset = {0, 1}
    jobs = plan_jobs(
        items,
        {"bm25": ranked, "dense": ranked},
        {it.qid: 7 for it in items},
        ["S0", "S1", "S2", "S3"],
        [1, 3, 5],
        repeats=3,
        repeat_subset=subset,
    )
    n = len(items)
    assert len(jobs) == n * 2 + 2 * 3 * (n + 2 * len(subset))
    assert len({job.key for job in jobs}) == len(jobs)
    s1_k3 = next(j for j in jobs if j.scenario == "S1" and j.k == 3)
    assert s1_k3.context_ids == (100, 101, 102)


def test_judge_prompt_and_parsing():
    prompt = build_judge_prompt("Apa tujuan diet?", "acuan", "prediksi")
    assert "5 = Seluruh informasi penting" in prompt
    assert parse_verdict('{"skor": 4, "alasan": "hampir lengkap"}').score == 4
    assert parse_verdict('```json\n{"skor": 2, "alasan": "x"}\n```').parsed
    assert parse_verdict("Skor: 3 karena sebagian").score == 3
    assert parse_verdict("tidak jelas").score is None


@pytest.mark.parametrize("text", ['{"skor": 10, "alasan": "x"}', "Skor: 45", '{"skor": 0}'])
def test_judge_score_outside_the_rubric_is_not_truncated_to_a_valid_one(text):
    assert parse_verdict(text).score is None
