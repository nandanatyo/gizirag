"""Dense retrieval with BGE-M3 (dense mode) and an exact FAISS inner-product index.

Embeddings are L2-normalized, so the inner product equals cosine similarity
(Persamaan 2.3). One global ``IndexFlatIP`` holds all chunks; a query is searched only
over the chunks of its document through an ID selector, and ``k`` equals the number of
those chunks, so every candidate receives a score, exactly as in BM25.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from ..data import Corpus

logger = logging.getLogger(__name__)


class Encoder(Protocol):
    model_name: str

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray: ...


class SentenceTransformerEncoder:
    """BGE-M3 dense embeddings via sentence-transformers (CLS pooling, normalized)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: str = "auto",
        max_seq_length: int = 8192,
        fp16: bool = True,
    ) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = model_name
        self.device = device
        self.model = SentenceTransformer(model_name, device=device)
        self.model.max_seq_length = max_seq_length
        if fp16 and device == "cuda":
            self.model.half()

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        vectors = self.model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 100,
        )
        return np.ascontiguousarray(vectors, dtype=np.float32)


class FlatIPIndex:
    """Exact inner-product search restricted to a subset of ids."""

    def __init__(self, embeddings: np.ndarray) -> None:
        import faiss

        self._faiss = faiss
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(np.ascontiguousarray(embeddings, dtype=np.float32))

    def search_subset(self, query: np.ndarray, ids: Sequence[int]) -> np.ndarray:
        """Return the similarity of ``query`` to every id in ``ids`` (same order as ``ids``)."""
        faiss = self._faiss
        id_array = np.asarray(ids, dtype=np.int64)
        params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(id_array))
        sims, found = self.index.search(
            query.reshape(1, -1).astype(np.float32), len(id_array), params=params
        )
        position = {int(cid): j for j, cid in enumerate(id_array)}
        scores = np.full(len(id_array), -np.inf, dtype=np.float64)
        for sim, cid in zip(sims[0], found[0], strict=True):
            if cid >= 0:
                scores[position[int(cid)]] = float(sim)
        return scores

    def size_bytes(self) -> int:
        return int(self._faiss.serialize_index(self.index).nbytes)


def corpus_fingerprint(corpus: Corpus, model_name: str) -> str:
    digest = hashlib.sha256(model_name.encode())
    for chunk in corpus.chunks:
        digest.update(chunk.text.encode("utf-8"))
    return digest.hexdigest()[:16]


class DenseRetriever:
    name = "dense"

    def __init__(
        self,
        corpus: Corpus,
        encoder: Encoder,
        batch_size: int = 32,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.corpus = corpus
        self.encoder = encoder
        self.batch_size = batch_size
        self.embeddings = self._load_or_encode(cache_dir)
        self.index = FlatIPIndex(self.embeddings)
        self._query_cache: dict[str, np.ndarray] = {}

    def _load_or_encode(self, cache_dir: str | Path | None) -> np.ndarray:
        fingerprint = corpus_fingerprint(self.corpus, self.encoder.model_name)
        if cache_dir is not None:
            cache = Path(cache_dir) / f"embeddings_{fingerprint}.npy"
            if cache.exists():
                logger.info("Loading cached chunk embeddings from %s", cache)
                return np.load(cache)
        vectors = self.encoder.encode(self.corpus.texts(), batch_size=self.batch_size)
        if cache_dir is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, vectors)
            meta = {
                "model": self.encoder.model_name,
                "chunks": len(self.corpus),
                "dim": int(vectors.shape[1]),
            }
            cache.with_suffix(".json").write_text(json.dumps(meta, indent=2))
        return vectors

    def encode_queries(self, questions: Sequence[str]) -> None:
        """Encode all distinct questions once (the dataset has only eight templates)."""
        missing = sorted({q for q in questions if q not in self._query_cache})
        if missing:
            for q, vec in zip(missing, self.encoder.encode(missing, self.batch_size), strict=True):
                self._query_cache[q] = vec

    def query_vector(self, question: str) -> np.ndarray:
        if question not in self._query_cache:
            self.encode_queries([question])
        return self._query_cache[question]

    def score_document(self, doc_id: str, question: str) -> tuple[list[int], np.ndarray]:
        candidate_ids = self.corpus.doc_chunk_ids(doc_id)
        scores = self.index.search_subset(self.query_vector(question), candidate_ids)
        return candidate_ids, scores
