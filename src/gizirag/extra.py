"""Exploratory retrieval analyses outside the main design (not reported in the thesis).

Three robustness checks, all at the retrieval level only (no generation, no LLM judge):

A. BM25 with Sastrawi stemming on questions and chunks.
B. multilingual-e5-large as a second dense retriever ("query: " / "passage: " prefixes).
C. Paraphrased questions: each template question is replaced by researcher-written paraphrases
   while the gold chunk, the document and the candidate set stay the same.

Every comparison reuses the tie-breaking, metrics and tests of the main analysis (R1, R2, R4),
so the numbers are directly comparable with the main results.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .data import Corpus, QAItem
from .preprocessing import Preprocessor

RETRIEVAL_KS = (1, 3, 5, 10)
QUESTION_TYPES = (
    "skrining",
    "status_gizi",
    "biokimia",
    "diagnosis_pes",
    "tujuan_diet",
    "prinsip_diet",
    "syarat_diet",
    "pedoman_diet",
)


# --------------------------------------------------------------------------- A: stemming
def stem_token_changes(
    texts: Iterable[str], base: Preprocessor, stemmer: Callable[[str], str]
) -> dict[str, int]:
    """How many tokens stemming changes, after the main preprocessing steps."""
    occurrences = changed_occurrences = 0
    types: set[str] = set()
    changed_types: set[str] = set()
    stemmed_types: set[str] = set()
    for text in texts:
        for token in base(text):
            stem = stemmer(token)
            occurrences += 1
            types.add(token)
            stemmed_types.add(stem)
            if stem != token:
                changed_occurrences += 1
                changed_types.add(token)
    return {
        "token_occurrences": occurrences,
        "changed_occurrences": changed_occurrences,
        "token_types": len(types),
        "changed_types": len(changed_types),
        "types_after_stemming": len(stemmed_types),
    }


def stemming_preprocessor(base: Preprocessor, stemmer: Callable[[str], str]) -> Preprocessor:
    """Same stopwords and minimum length as the main preprocessor, plus stemming."""
    return Preprocessor(base.stopwords, base.min_token_length, stemmer)


# --------------------------------------------------------------------------- B: E5
def prefixed_corpus(corpus: Corpus, prefix: str) -> Corpus:
    """Copy of the corpus whose chunk texts start with ``prefix`` (ids and documents unchanged)."""
    return corpus.with_texts([prefix + c.text for c in corpus.chunks])


def prefixed_items(items: Sequence[QAItem], prefix: str) -> list[QAItem]:
    return [dataclasses.replace(item, question=prefix + item.question) for item in items]


def count_truncated(token_counts: Iterable[int], limit: int) -> int:
    """Number of inputs whose token count (special tokens included) exceeds ``limit``."""
    return sum(1 for n in token_counts if n > limit)


# --------------------------------------------------------------------------- C: paraphrases
def load_paraphrases(
    path: str | Path, question_types: Sequence[str] = QUESTION_TYPES, per_type: int = 2
) -> dict[str, list[str]]:
    """Read ``{question type: [paraphrase, ...]}`` and check that it is complete."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    missing = [t for t in question_types if t not in data]
    if missing:
        raise ValueError(f"Paraphrases missing for question types: {missing}")
    out: dict[str, list[str]] = {}
    for qtype in question_types:
        texts = [str(t).strip() for t in data[qtype] or []]
        if len(texts) != per_type or not all(texts):
            raise ValueError(f"{qtype}: expected {per_type} non-empty paraphrases, got {texts}")
        out[qtype] = texts
    extra = sorted(set(data) - set(question_types))
    if extra:
        raise ValueError(f"Unknown question types in paraphrase file: {extra}")
    return out


def paraphrased_items(
    items: Sequence[QAItem], paraphrases: Mapping[str, Sequence[str]], index: int
) -> list[QAItem]:
    """Replace each question by paraphrase ``index`` of its type; everything else is kept."""
    return [dataclasses.replace(item, question=paraphrases[item.qtype][index]) for item in items]


# --------------------------------------------------------------------------- comparisons
def summarize(table: pd.DataFrame) -> dict:
    cols = ["rr", *[f"recall@{k}" for k in RETRIEVAL_KS]]
    return {
        "n": int(len(table)),
        "overall": table[cols].mean().round(4).to_dict(),
        "by_question_type": table.groupby("qtype")[cols].mean().round(4).to_dict(orient="index"),
    }


def compare_tables(a: pd.DataFrame, b: pd.DataFrame, ws) -> dict:
    """R4-style family (MRR + Recall@K) for two per-question tables, Holm within the family."""
    from .pipeline import _apply_holm, _binary_report, _paired_report

    merged = a.merge(b, on="qid", suffixes=("_a", "_b"))
    docs = merged["doc_id_a"].to_numpy()
    family = {"mrr": _paired_report(merged["rr_a"].to_numpy(), merged["rr_b"].to_numpy(), docs, ws)}
    for k in RETRIEVAL_KS:
        family[f"recall@{k}"] = _binary_report(
            merged[f"recall@{k}_a"].to_numpy(bool), merged[f"recall@{k}_b"].to_numpy(bool), docs, ws
        )
    return _apply_holm(family, ws.cfg.statistics.alpha)


def paired_rr_family(pairs: Mapping[str, tuple[np.ndarray, np.ndarray]], docs, ws) -> dict:
    """Paired randomization on RR for several named pairs, Holm over the pairs."""
    from .pipeline import _apply_holm, _paired_report

    family = {name: _paired_report(x, y, docs, ws) for name, (x, y) in pairs.items()}
    return _apply_holm(family, ws.cfg.statistics.alpha)
