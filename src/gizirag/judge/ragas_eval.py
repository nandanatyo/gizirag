"""Adapter for RAGAS 0.4.4 (``ragas.metrics.collections``).

RAGAS changes its API between minor versions, so the version is pinned in
``pyproject.toml`` and everything RAGAS-specific stays in this file. The judge LLM is
called through the OpenAI API or an OpenAI-compatible endpoint. For OpenAI reasoning
models (GPT-5 and later) RAGAS itself replaces ``temperature`` with 1.0, the only value
those models accept, and sends ``max_completion_tokens``; no temperature is passed here
for them. Answer relevancy needs an embedding model; multilingual-e5 is used instead of
BGE-M3 so that the metric does not share a model with one of the compared retrievers.
"""

from __future__ import annotations

import asyncio
import math
import os
from collections.abc import Mapping, Sequence
from typing import Any

from ..config import EndpointConfig
from ..data import Corpus, QAItem
from ..generation.backends import run_concurrently
from ..io import JsonlCheckpoint

RAGAS_VERSION = "0.4.4"

# RAGAS sends anonymous usage telemetry by default; research data stays local.
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
METRIC_NAMES = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


def _e5_embeddings(model_name: str):
    """multilingual-e5 expects a 'query: ' prefix; wrap it as a RAGAS embedding."""
    from ragas.embeddings import BaseRagasEmbedding
    from sentence_transformers import SentenceTransformer

    class E5Embeddings(BaseRagasEmbedding):
        def __init__(self) -> None:
            super().__init__()
            self.model = SentenceTransformer(model_name)

        def embed_text(self, text: str, **kwargs: Any) -> list[float]:
            vector = self.model.encode("query: " + text, normalize_embeddings=True)
            return vector.tolist()

        async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
            return await asyncio.to_thread(self.embed_text, text)

    return E5Embeddings()


class UsageCounter:
    """Adds up the tokens of every judge call that RAGAS makes (RAGAS does not report them)."""

    def __init__(self) -> None:
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def wrap(self, client: Any) -> Any:
        """Count usage on ``client.chat.completions.create`` before RAGAS patches it."""
        original = client.chat.completions.create

        async def counted_create(*args: Any, **kwargs: Any) -> Any:
            response = await original(*args, **kwargs)
            usage = getattr(response, "usage", None)
            self.calls += 1
            self.input_tokens += getattr(usage, "prompt_tokens", 0) or 0
            self.output_tokens += getattr(usage, "completion_tokens", 0) or 0
            return response

        client.chat.completions.create = counted_create
        return client

    def as_dict(self) -> dict[str, int]:
        return {
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }


def judge_model_args(judge: EndpointConfig, max_tokens: int) -> dict[str, Any]:
    """Extra arguments RAGAS forwards to every judge call."""
    args: dict[str, Any] = {"max_tokens": max_tokens}
    if judge.temperature is not None:
        args["temperature"] = judge.temperature
    if judge.reasoning_effort is not None:
        args["reasoning_effort"] = judge.reasoning_effort
    if judge.service_tier is not None:
        args["service_tier"] = judge.service_tier
    return args


def build_metrics(
    judge: EndpointConfig,
    embedding_model: str,
    instructor_mode: str = "json",
    max_tokens: int = 4096,
    counter: UsageCounter | None = None,
) -> dict[str, Any]:
    import instructor
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecisionWithReference,
        ContextRecall,
        Faithfulness,
    )

    if judge.provider == "anthropic":
        raise ValueError("The RAGAS judge must not be a Claude model (generator family)")
    mode = {"json": instructor.Mode.JSON, "md_json": instructor.Mode.MD_JSON}[instructor_mode]
    # Flex requests can wait in a queue, so they get a longer timeout and more retries.
    flex = judge.service_tier == "flex"
    client = AsyncOpenAI(
        base_url=judge.base_url,
        api_key=judge.api_key(),
        timeout=900.0 if flex else 600.0,
        max_retries=8 if flex else 2,
    )
    if counter is not None:
        client = counter.wrap(client)
    llm = llm_factory(
        judge.model,
        provider="openai",
        client=client,
        mode=mode,
        **judge_model_args(judge, max_tokens),
    )
    return {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=_e5_embeddings(embedding_model)),
        "context_precision": ContextPrecisionWithReference(llm=llm),
        "context_recall": ContextRecall(llm=llm),
    }


async def score_answer(
    metrics: Mapping[str, Any], question: str, answer: str, contexts: Sequence[str], reference: str
) -> dict[str, float | str]:
    """Compute the four RAGAS scores; a failing metric is stored as NaN with its error."""
    calls = {
        "faithfulness": lambda m: m.ascore(
            user_input=question, response=answer, retrieved_contexts=list(contexts)
        ),
        "answer_relevancy": lambda m: m.ascore(user_input=question, response=answer),
        "context_precision": lambda m: m.ascore(
            user_input=question, reference=reference, retrieved_contexts=list(contexts)
        ),
        "context_recall": lambda m: m.ascore(
            user_input=question, retrieved_contexts=list(contexts), reference=reference
        ),
    }
    out: dict[str, float | str] = {}
    for name in METRIC_NAMES:
        try:
            result = await calls[name](metrics[name])
            out[name] = float(result.value)
        except Exception as exc:  # noqa: BLE001 - keep the run going, record the error
            out[name] = math.nan
            out[f"{name}_error"] = f"{type(exc).__name__}: {exc}"[:300]
    return out


def run_ragas(
    answers: Sequence[Mapping],
    items: Mapping[int, QAItem],
    corpus: Corpus,
    metrics: Mapping[str, Any],
    checkpoint_path: str,
    concurrency: int = 8,
) -> dict[str, int]:
    checkpoint = JsonlCheckpoint(checkpoint_path)
    pending = [a for a in answers if a["key"] not in checkpoint]

    async def worker(answer: Mapping) -> None:
        item = items[answer["qid"]]
        contexts = [corpus.chunks[i].text for i in answer["context_ids"]]
        scores = await score_answer(metrics, item.question, answer["answer"], contexts, item.answer)
        checkpoint.write(
            {
                "key": answer["key"],
                "qid": answer["qid"],
                "scenario": answer["scenario"],
                "k": answer["k"],
                "repeat": answer["repeat"],
                "ragas_version": RAGAS_VERSION,
                **scores,
            }
        )

    results = asyncio.run(run_concurrently(pending, worker, concurrency, "ragas"))
    return {"pending": len(pending), "failed": sum(isinstance(r, BaseException) for r in results)}
