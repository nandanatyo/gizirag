"""BM25 sparse retrieval implemented directly from Persamaan 2.1 and 2.2.

The implementation is deliberately small so that every number can be traced back to the
manual calculation in Subbab 4.4.3. IDF uses the Lucene variant with "+1" inside the
logarithm, which keeps every weight positive.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..data import Corpus
from ..preprocessing import Preprocessor


@dataclass(frozen=True)
class BM25Params:
    k1: float = 1.5
    b: float = 0.75


class BM25Index:
    """Term statistics of one collection of chunks."""

    def __init__(self, tokenized: Sequence[Sequence[str]], params: BM25Params | None = None):
        self.params = params or BM25Params()
        self.term_freqs = [Counter(tokens) for tokens in tokenized]
        self.lengths = np.array([len(tokens) for tokens in tokenized], dtype=np.float64)
        self.n = len(tokenized)
        self.avgdl = float(self.lengths.mean()) if self.n else 0.0
        self.doc_freq: Counter = Counter()
        for tf in self.term_freqs:
            self.doc_freq.update(tf.keys())

    def idf(self, term: str) -> float:
        """Persamaan 2.2: ln((N - n(q) + 0.5) / (n(q) + 0.5) + 1)."""
        n_q = self.doc_freq.get(term, 0)
        return math.log((self.n - n_q + 0.5) / (n_q + 0.5) + 1.0)

    def score(self, query_tokens: Sequence[str], positions: Sequence[int]) -> np.ndarray:
        """Persamaan 2.1 for the chunks at ``positions`` of this index.

        Repeated query terms contribute once per occurrence, as in the sum over q_1..q_n.
        """
        k1, b = self.params.k1, self.params.b
        scores = np.zeros(len(positions), dtype=np.float64)
        for term in query_tokens:
            if term not in self.doc_freq:
                continue
            idf = self.idf(term)
            for j, pos in enumerate(positions):
                f = self.term_freqs[pos].get(term, 0)
                if f:
                    norm = k1 * (1.0 - b + b * self.lengths[pos] / self.avgdl)
                    scores[j] += idf * f * (k1 + 1.0) / (f + norm)
        return scores


class BM25Retriever:
    """Scores every chunk of the queried document.

    ``scope="corpus"``: IDF and avgdl come from the whole corpus (main configuration).
    ``scope="document"``: statistics come from the queried document only (analysis R6).
    In both cases only the chunks of the queried document are candidates.
    """

    name = "bm25"

    def __init__(
        self,
        corpus: Corpus,
        preprocessor: Preprocessor,
        params: BM25Params | None = None,
        scope: str = "corpus",
        tokenized: list[list[str]] | None = None,
    ) -> None:
        if scope not in {"corpus", "document"}:
            raise ValueError("scope must be 'corpus' or 'document'")
        self.corpus = corpus
        self.preprocessor = preprocessor
        self.scope = scope
        self.tokenized = tokenized or [preprocessor(c.text) for c in corpus.chunks]
        if scope == "corpus":
            self._global = BM25Index(self.tokenized, params)
        else:
            self._per_doc = {
                doc: BM25Index([self.tokenized[i] for i in ids], params)
                for doc, ids in corpus.by_doc.items()
            }

    def score_document(self, doc_id: str, question: str) -> tuple[list[int], np.ndarray]:
        candidate_ids = self.corpus.doc_chunk_ids(doc_id)
        query = self.preprocessor(question)
        if self.scope == "corpus":
            scores = self._global.score(query, candidate_ids)
        else:
            scores = self._per_doc[doc_id].score(query, range(len(candidate_ids)))
        return candidate_ids, scores
