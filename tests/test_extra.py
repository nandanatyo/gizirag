"""Exploratory analyses A to C: helpers tested on synthetic data only (no models, no network)."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gizirag import extra
from gizirag.config import StatisticsConfig
from gizirag.data import Chunk, Corpus, QAItem
from gizirag.preprocessing import Preprocessor


def _corpus():
    return Corpus([
        Chunk(0, "d1", 1, 0, "makanan diberikan"),
        Chunk(1, "d1", 1, 1, "tujuan diet"),
        Chunk(2, "d2", 1, 0, "syarat diet"),
    ])


def _item(qid, qtype="tujuan_diet", question="Apa tujuan diet pada pasien ini?"):
    return QAItem(qid, "d1", 1, 1, question, "acuan", "ctx", qtype)


def _ws():
    cfg = SimpleNamespace(statistics=StatisticsConfig(permutations=500, bootstrap=200), seed=0)
    return SimpleNamespace(cfg=cfg)


def test_stem_token_changes_counts_occurrences_and_types():
    base = Preprocessor(stopwords=frozenset({"pada"}))

    def stemmer(token):
        return token[:-3] if token.endswith("kan") else token

    out = extra.stem_token_changes(["berikan makanan pada pasien", "berikan diet"], base, stemmer)
    assert out == {
        "token_occurrences": 5,
        "changed_occurrences": 2,
        "token_types": 4,
        "changed_types": 1,
        "types_after_stemming": 4,
    }


def test_stemming_preprocessor_keeps_main_settings():
    base = Preprocessor(stopwords=frozenset({"yang"}), min_token_length=3)
    stem = extra.stemming_preprocessor(base, str.upper)
    assert stem.stopwords == base.stopwords and stem.min_token_length == 3
    assert stem("makanan yang di") == ["MAKANAN"]


def test_prefixes_keep_ids_documents_and_gold():
    corpus = extra.prefixed_corpus(_corpus(), "passage: ")
    assert corpus.texts()[1] == "passage: tujuan diet"
    assert corpus.doc_chunk_ids("d1") == [0, 1]
    item = extra.prefixed_items([_item(7)], "query: ")[0]
    assert item.question.startswith("query: Apa") and item.gold_key == ("d1", 1, 1)


def test_count_truncated():
    assert extra.count_truncated([10, 512, 513, 900], 512) == 2


def test_load_paraphrases_validates(tmp_path):
    good = {t: [f"{t} satu", f"{t} dua"] for t in extra.QUESTION_TYPES}
    path = tmp_path / "p.yaml"
    path.write_text(_yaml(good), encoding="utf-8")
    assert extra.load_paraphrases(path)["skrining"] == ["skrining satu", "skrining dua"]
    bad = dict(good, skrining=["hanya satu"])
    path.write_text(_yaml(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="expected 2"):
        extra.load_paraphrases(path)
    missing = {k: v for k, v in good.items() if k != "biokimia"}
    path.write_text(_yaml(missing), encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        extra.load_paraphrases(path)
    unknown = dict(good, lainnya=["a", "b"])
    path.write_text(_yaml(unknown), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown"):
        extra.load_paraphrases(path)


def _yaml(data):
    import yaml

    return yaml.safe_dump(data, allow_unicode=True)


def test_paraphrased_items_change_only_the_question():
    items = [_item(1), _item(2, "syarat_diet", "Bagaimana syarat diet pasien ini?")]
    paraphrases = {"tujuan_diet": ["T1", "T2"], "syarat_diet": ["S1", "S2"]}
    out = extra.paraphrased_items(items, paraphrases, 1)
    assert [i.question for i in out] == ["T2", "S2"]
    assert [(i.qid, i.doc_id, i.gold_key) for i in out] == [
        (i.qid, i.doc_id, i.gold_key) for i in items
    ]


def _table(rr, recall, docs):
    data = {"qid": range(len(rr)), "doc_id": docs, "qtype": "tujuan_diet", "rr": rr}
    for k in extra.RETRIEVAL_KS:
        data[f"recall@{k}"] = recall
    return pd.DataFrame(data)


def test_compare_tables_family_and_summary():
    rng = np.random.default_rng(0)
    docs = np.repeat([f"d{i}" for i in range(10)], 4)
    rr_a = rng.uniform(0, 1, 40)
    a = _table(rr_a, rr_a > 0.5, docs)
    result = extra.compare_tables(a, a.copy(), _ws())
    assert set(result) == {"mrr", "recall@1", "recall@3", "recall@5", "recall@10"}
    assert result["mrr"]["difference"] == pytest.approx(0.0)
    assert not any(r["reject_h0"] for r in result.values())
    better = _table(np.minimum(rr_a + 0.4, 1.0), np.ones(40, bool), docs)
    assert extra.compare_tables(better, a, _ws())["mrr"]["reject_h0"]
    summary = extra.summarize(a)
    assert summary["n"] == 40 and summary["overall"]["rr"] == pytest.approx(rr_a.mean(), abs=1e-4)


def test_paired_rr_family_holm_over_pairs():
    rng = np.random.default_rng(1)
    docs = np.repeat([f"d{i}" for i in range(10)], 4)
    x = rng.uniform(0, 1, 40)
    shifted = x - 0.3 + rng.normal(0, 0.05, 40)
    out = extra.paired_rr_family({"same": (x, x.copy()), "shift": (x, shifted)}, docs, _ws())
    assert not out["same"]["reject_h0"] and out["shift"]["reject_h0"]
    assert out["shift"]["p_holm"] >= out["shift"]["p_value"]
