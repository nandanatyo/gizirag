"""R8: sensitivity of the sparse versus dense comparison to the chunking (exploratory).

The released corpus is cut into fixed pieces of at most 1000 characters with an overlap.
This analysis rebuilds the same (masked) text, cuts it again along the document structure
(``gizirag.rechunk``), maps every gold chunk onto the new chunks and repeats the retrieval
comparison on both chunkings. MRR and Recall@K are not compared across chunkings because the
gold definition and the number of candidates differ; answer coverage at a fixed budget of
content tokens is the measure that is comparable across chunkings.
"""

from __future__ import annotations

import statistics as pystats
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import comb

import numpy as np
import pandas as pd

from .data import Corpus
from .metrics.retrieval import answer_coverage, recall_at_k, reciprocal_rank
from .ranking import question_rng, rank_candidates
from .rechunk import map_gold, rebuild_documents, structure_corpus

MAX_CHARS = 1000
MIN_FILL = 0.5
GOLD_MIN_SHARE = 0.3
GOLD_MIN_SHARE_CHECK = 0.5
TOKEN_BUDGETS = (75, 225, 375)
RETRIEVAL_KS = (1, 3, 5, 10)


# --------------------------------------------------------------------------- metrics
def random_recall_any_at_k(k: int, n: int, g: int = 1) -> float:
    """Expected Recall@K under a uniform shuffle when g of n candidates are gold:
    1 - C(n-g, K) / C(n, K). Equals K/n for g = 1."""
    k = min(k, n)
    return 1.0 - comb(n - g, k) / comb(n, k)


def random_reciprocal_rank_any(n: int, g: int = 1) -> float:
    """Expected 1/rank of the first of g gold chunks under a uniform shuffle.

    P(first gold at rank r) = C(n - r, g - 1) / C(n, g); equals H_n / n for g = 1.
    """
    total = comb(n, g)
    return sum(comb(n - r, g - 1) / total / r for r in range(1, n - g + 2))


def coverage_at_budget(
    answer_tokens: Sequence[str], ranked_chunk_tokens: Iterable[Sequence[str]], budget: int
) -> float:
    """Answer coverage of the first ``budget`` content tokens of the ranked chunks.

    Chunks are read in rank order and the last one is cut at the budget, so chunkings with
    different chunk sizes are compared on the same amount of context.
    """
    window: list[str] = []
    for tokens in ranked_chunk_tokens:
        window.extend(tokens[: budget - len(window)])
        if len(window) >= budget:
            break
    return answer_coverage(answer_tokens, [window])


# --------------------------------------------------------------------------- views
@dataclass
class ChunkingView:
    """One way of cutting the reports, with the gold chunk ids of every question."""

    name: str
    corpus: Corpus
    tokenized: list[list[str]]
    gold: dict[int, list[int]]


def corpus_profile(corpus: Corpus, tokenized: Sequence[Sequence[str]]) -> dict:
    chars = np.array([len(c.text) for c in corpus.chunks])
    sizes = [len(ids) for ids in corpus.by_doc.values()]
    ends = [c.text.rstrip().endswith((".", "!", "?", ":")) for c in corpus.chunks]
    return {
        "mean_content_tokens_per_chunk": round(float(np.mean([len(t) for t in tokenized])), 2),
        "chunks": len(corpus),
        "chunks_per_document": {
            "min": min(sizes),
            "median": pystats.median(sizes),
            "max": max(sizes),
        },
        "chars_per_chunk": {f"p{p}": float(np.percentile(chars, p)) for p in (5, 25, 50, 75, 95)},
        "share_exactly_max_chars": round(float(np.mean(chars == MAX_CHARS)), 4),
        "share_ending_with_sentence_mark": round(float(np.mean(ends)), 4),
    }


def keyword_in_gold(ws, view: ChunkingView) -> dict[str, float]:
    """Share of questions whose gold chunk(s) contain the keyword of the question type."""
    from .pipeline import QUESTION_KEYWORDS

    hits: Counter = Counter()
    totals: Counter = Counter()
    for item in ws.items:
        if item.qid not in view.gold:
            continue
        totals[item.qtype] += 1
        texts = [view.corpus.chunks[i].text for i in view.gold[item.qid]]
        hits[item.qtype] += any(p.search(t) for p in QUESTION_KEYWORDS[item.qtype] for t in texts)
    return {qtype: round(hits[qtype] / totals[qtype], 4) for qtype in sorted(totals)}


def chunking_views(ws, min_share: float = GOLD_MIN_SHARE) -> tuple[list[ChunkingView], dict]:
    """The released chunks and the structure-aware cut of the same masked text."""
    documents, rebuild = rebuild_documents(ws.corpus)
    new_corpus, new_spans = structure_corpus(documents, MAX_CHARS, MIN_FILL)
    original_gold: dict[int, list[int]] = {}
    new_gold: dict[int, list[int]] = {}
    for item in ws.items:
        old = ws.gold_chunk(item.qid)
        if old is None:
            continue
        original_gold[item.qid] = [old]
        span = documents[item.doc_id].spans[old]
        positions = map_gold(span, new_spans[item.doc_id], min_share)
        new_gold[item.qid] = [new_corpus.by_doc[item.doc_id][p] for p in positions]
    views = [
        ChunkingView("original", ws.corpus, ws.tokenized, original_gold),
        ChunkingView(
            "structure", new_corpus, [ws.preprocessor(c.text) for c in new_corpus.chunks], new_gold
        ),
    ]
    profile = {
        "rebuild": rebuild,
        "original": corpus_profile(ws.corpus, views[0].tokenized),
        "structure": corpus_profile(new_corpus, views[1].tokenized),
        "gold_min_share": min_share,
        "structure_gold_chunks_per_question": dict(
            sorted(Counter(len(g) for g in new_gold.values()).items())
        ),
        "keyword_in_gold": {view.name: keyword_in_gold(ws, view) for view in views},
    }
    return views, profile


# --------------------------------------------------------------------------- tables
def chunking_table(ws, view: ChunkingView, method: str, retriever) -> pd.DataFrame:
    """Per-question metrics on one chunking (multi-gold aware)."""
    items = [item for item in ws.items if item.qid in view.gold]
    if hasattr(retriever, "encode_queries"):
        retriever.encode_queries([item.question for item in items])
    rows = []
    for item in items:
        candidate_ids, scores = retriever.score_document(item.doc_id, item.question)
        order = rank_candidates(np.asarray(scores), question_rng(ws.cfg.seed, item.qid))
        ranked = [candidate_ids[i] for i in order]
        gold = set(view.gold[item.qid])
        first = next(rank for rank, cid in enumerate(ranked, start=1) if cid in gold)
        n, g = len(ranked), len(gold)
        answer_tokens = ws.preprocessor(item.answer)
        row = {
            "qid": item.qid,
            "doc_id": item.doc_id,
            "qtype": item.qtype,
            "chunking": view.name,
            "method": method,
            "n_candidates": n,
            "n_gold": g,
            "first_gold_rank": first,
            "rr": reciprocal_rank(first),
            "random_rr": random_reciprocal_rank_any(n, g),
        }
        for k in RETRIEVAL_KS:
            kk = min(k, n)
            row[f"recall@{k}"] = recall_at_k(first, kk)
            row[f"random_recall@{k}"] = random_recall_any_at_k(kk, n, g)
            row[f"coverage@{k}"] = answer_coverage(
                answer_tokens, [view.tokenized[i] for i in ranked[:kk]]
            )
        for budget in TOKEN_BUDGETS:
            row[f"coverage@{budget}tok"] = coverage_at_budget(
                answer_tokens, (view.tokenized[i] for i in ranked), budget
            )
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- statistics
def chunking_statistics(ws, tables: dict[tuple[str, str], pd.DataFrame]) -> dict:
    """Within-chunking BM25 vs BGE-M3, chunking effect per method, and the interaction."""
    from .pipeline import _apply_holm, _binary_report, _paired_report

    alpha = ws.cfg.statistics.alpha
    budget_cols = [f"coverage@{b}tok" for b in TOKEN_BUDGETS]
    chunkings = ("original", "structure")

    def paired(a: pd.DataFrame, b: pd.DataFrame, column: str) -> dict:
        merged = a[["qid", "doc_id", column]].merge(b[["qid", column]], on="qid")
        return _paired_report(
            merged[f"{column}_x"].to_numpy(float),
            merged[f"{column}_y"].to_numpy(float),
            merged["doc_id"].to_numpy(),
            ws,
        )

    result: dict = {"within_chunking": {}, "chunking_effect": {}, "interaction": {}}
    for chunking in chunkings:
        a, b = tables[(chunking, "bm25")], tables[(chunking, "dense")]
        family = {"mrr": paired(a, b, "rr")}
        for k in RETRIEVAL_KS:
            merged = a[["qid", "doc_id", f"recall@{k}"]].merge(b[["qid", f"recall@{k}"]], on="qid")
            family[f"recall@{k}"] = _binary_report(
                merged[f"recall@{k}_x"].to_numpy(bool),
                merged[f"recall@{k}_y"].to_numpy(bool),
                merged["doc_id"].to_numpy(),
                ws,
            )
        for column in budget_cols:
            family[column] = paired(a, b, column)
        result["within_chunking"][chunking] = _apply_holm(family, alpha)
    original, structure = (result["within_chunking"][c] for c in chunkings)
    result["same_conclusion"] = {
        metric: bool(
            original[metric]["reject_h0"] == structure[metric]["reject_h0"]
            and (
                not original[metric]["reject_h0"]
                or np.sign(original[metric]["mean_a"] - original[metric]["mean_b"])
                == np.sign(structure[metric]["mean_a"] - structure[metric]["mean_b"])
            )
        )
        for metric in original
    }
    for method in ("bm25", "dense"):
        a, b = tables[("structure", method)], tables[("original", method)]
        family = {column: paired(a, b, column) for column in budget_cols}
        result["chunking_effect"][method] = _apply_holm(family, alpha)
    gaps = {
        c: tables[(c, "bm25")]
        .merge(tables[(c, "dense")], on=["qid", "doc_id"], suffixes=("_s", "_d"))
        .set_index("qid")
        for c in chunkings
    }
    qids = gaps["original"].index.intersection(gaps["structure"].index)
    docs = gaps["original"].loc[qids, "doc_id"].to_numpy()
    family = {}
    for column in budget_cols:
        gap = {c: gaps[c].loc[qids, f"{column}_s"] - gaps[c].loc[qids, f"{column}_d"] for c in gaps}
        family[column] = _paired_report(
            gap["structure"].to_numpy(float), gap["original"].to_numpy(float), docs, ws
        )
    result["interaction"] = _apply_holm(family, alpha)
    return result


def summarize_tables(tables: dict[tuple[str, str], pd.DataFrame]) -> dict:
    cols = [
        c
        for c in next(iter(tables.values())).columns
        if c in ("rr", "random_rr", "n_gold")
        or c.startswith(("recall@", "random_recall@", "coverage@"))
    ]
    return {
        "means": {
            f"{chunking}|{method}": table[cols].mean().round(4).to_dict()
            for (chunking, method), table in tables.items()
        },
        "by_question_type_mrr": {
            f"{chunking}|{method}": table.groupby("qtype")["rr"].mean().round(4).to_dict()
            for (chunking, method), table in tables.items()
        },
    }
