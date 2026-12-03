"""Retrieval metrics (Subbab 2.2.7 and 4.4.5)."""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache

import numpy as np


def reciprocal_rank(rank: int | None) -> float:
    """1/rank of the gold chunk; 0 when the gold chunk is not among the candidates."""
    return 0.0 if rank is None else 1.0 / rank


def recall_at_k(rank: int | None, k: int) -> float:
    """With exactly one gold chunk per question, Recall@K equals hit@K."""
    return float(rank is not None and rank <= k)


@cache
def harmonic(n: int) -> float:
    return float(np.sum(1.0 / np.arange(1, n + 1)))


def random_recall_at_k(k: int, n: int) -> float:
    """Expected Recall@K when n candidates are shuffled uniformly: K/n."""
    return min(k, n) / n


def random_reciprocal_rank(n: int) -> float:
    """Expected reciprocal rank under a uniform shuffle: H_n / n."""
    return harmonic(n) / n


def answer_coverage(answer_tokens: Sequence[str], chunk_tokens: Sequence[Sequence[str]]) -> float:
    """Share of answer tokens (with repetition) that occur in the union of the chunks (R7)."""
    if not answer_tokens:
        return float("nan")
    vocabulary = set().union(*map(set, chunk_tokens)) if chunk_tokens else set()
    return sum(token in vocabulary for token in answer_tokens) / len(answer_tokens)
