"""Turning candidate scores into a ranking, shared by both retrieval methods."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def question_rng(seed: int, qid: int) -> np.random.Generator:
    """Independent, reproducible random stream per question (order of processing is irrelevant)."""
    return np.random.default_rng([seed, qid])


def rank_candidates(scores: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Order candidate positions by descending score; ties are broken uniformly at random.

    BM25 often gives many chunks the same score (most visibly a score of zero when no
    query term occurs), so a deterministic tie-break such as "keep corpus order" would
    bias the rank of the gold chunk. A seeded random key keeps the result reproducible.
    """
    tiebreak = rng.random(scores.shape[0])
    return np.lexsort((tiebreak, -scores))  # last key is the primary sort key


@dataclass(frozen=True)
class RankedResult:
    qid: int
    method: str
    chunk_ids: list[int]  # all candidate chunk ids, best first
    scores: list[float]  # scores aligned with chunk_ids
    gold_rank: int | None  # 1-based rank of the gold chunk
    gold_score: float | None
    gold_ties: int  # other candidates with exactly the gold chunk's score

    def top(self, k: int) -> list[int]:
        return self.chunk_ids[:k]


def build_result(
    qid: int,
    method: str,
    candidate_ids: list[int],
    scores: np.ndarray,
    gold_chunk_id: int | None,
    rng: np.random.Generator,
) -> RankedResult:
    order = rank_candidates(scores, rng)
    ranked_ids = [candidate_ids[i] for i in order]
    ranked_scores = [float(scores[i]) for i in order]
    gold_rank = gold_score = None
    gold_ties = 0
    if gold_chunk_id is not None and gold_chunk_id in ranked_ids:
        gold_rank = ranked_ids.index(gold_chunk_id) + 1
        gold_score = ranked_scores[gold_rank - 1]
        gold_ties = int(np.sum(scores == gold_score)) - 1
    return RankedResult(qid, method, ranked_ids, ranked_scores, gold_rank, gold_score, gold_ties)
