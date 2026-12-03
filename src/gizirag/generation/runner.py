"""Answer generation for scenarios S0 to S3 (Tabel 4.13).

S0  no context (lower bound)            S1  BM25 top-K
S2  BGE-M3 + FAISS top-K                S3  gold chunk (practical upper bound)
S0B no context and no instruction to decline (supplementary closed-book reference)

All scenarios share one prompt template, one model and one fixed setting (for Claude: no
sampling parameters, a fixed effort level). Every question is generated once; the main
scenarios are repeated on a stratified subset to measure the variation of the model,
which is not deterministic.
"""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..data import Corpus, QAItem
from ..io import JsonlCheckpoint
from .backends import ChatBackend, Completion, run_concurrently
from .prompts import build_open_prompt, build_prompt, prompt_hash

RETRIEVAL_SCENARIOS = {"S1": "bm25", "S2": "dense"}


@dataclass(frozen=True)
class GenerationJob:
    qid: int
    scenario: str
    k: int  # 0 for S0 and S3
    repeat: int
    context_ids: tuple[int, ...]

    @property
    def key(self) -> str:
        return f"{self.qid}|{self.scenario}|k{self.k}|r{self.repeat}"


def stratified_subset(items: Sequence[QAItem], fraction: float, seed: int) -> set[int]:
    """Sample ``fraction`` of the questions of every question type (at least one)."""
    rng = np.random.default_rng(seed)
    by_type: dict[str, list[int]] = defaultdict(list)
    for item in items:
        by_type[item.qtype].append(item.qid)
    chosen: set[int] = set()
    for qtype in sorted(by_type):
        qids = sorted(by_type[qtype])
        n = max(1, round(fraction * len(qids)))
        chosen.update(int(q) for q in rng.choice(qids, size=n, replace=False))
    return chosen


def plan_jobs(
    items: Sequence[QAItem],
    rankings: Mapping[str, Mapping[int, Sequence[int]]],
    gold: Mapping[int, int | None],
    scenarios: Sequence[str],
    k_values: Sequence[int],
    repeats: int,
    repeat_subset: set[int],
) -> list[GenerationJob]:
    """Expand the experimental design into one job per generated answer."""
    jobs: list[GenerationJob] = []
    for item in items:
        if "S0" in scenarios:
            jobs.append(GenerationJob(item.qid, "S0", 0, 0, ()))
        if "S3" in scenarios and gold.get(item.qid) is not None:
            jobs.append(GenerationJob(item.qid, "S3", 0, 0, (gold[item.qid],)))
        for scenario, method in RETRIEVAL_SCENARIOS.items():
            if scenario not in scenarios:
                continue
            ranked = rankings[method][item.qid]
            n_repeats = repeats if item.qid in repeat_subset else 1
            for k in k_values:
                for r in range(n_repeats):
                    jobs.append(GenerationJob(item.qid, scenario, k, r, tuple(ranked[:k])))
    return jobs


def job_prompt(job: GenerationJob, items: Mapping[int, QAItem], corpus: Corpus) -> str:
    item = items[job.qid]
    if job.scenario == "S0B":
        return build_open_prompt(item.question)
    return build_prompt(item.question, [corpus.chunks[i].text for i in job.context_ids])


def answer_record(
    job: GenerationJob, prompt: str, completion: Completion, run_info: Mapping[str, object]
) -> dict:
    """One checkpoint line; the live and the batch path write exactly the same fields."""
    return {
        "key": job.key,
        "qid": job.qid,
        "scenario": job.scenario,
        "k": job.k,
        "repeat": job.repeat,
        "context_ids": list(job.context_ids),
        "prompt_sha": prompt_hash(prompt),
        "answer": completion.text,
        "model": completion.model,
        "stop_reason": completion.finish_reason,
        "prompt_tokens": completion.prompt_tokens,
        "completion_tokens": completion.completion_tokens,
        "latency_s": None if completion.latency_s is None else round(completion.latency_s, 4),
        **run_info,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


async def _generate(
    jobs: Sequence[GenerationJob],
    items: Mapping[int, QAItem],
    corpus: Corpus,
    backend: ChatBackend,
    checkpoint: JsonlCheckpoint,
    concurrency: int,
    run_info: Mapping[str, object],
) -> int:
    pending = [job for job in jobs if job.key not in checkpoint]

    async def worker(job: GenerationJob) -> None:
        prompt = job_prompt(job, items, corpus)
        completion = await backend.complete(prompt)
        checkpoint.write(answer_record(job, prompt, completion, run_info))

    results = await run_concurrently(pending, worker, concurrency, "generation")
    return sum(isinstance(r, BaseException) for r in results)


def run_generation(
    jobs: Sequence[GenerationJob],
    items: Sequence[QAItem],
    corpus: Corpus,
    backend: ChatBackend,
    checkpoint_path: str | Path,
    concurrency: int = 16,
    run_info: Mapping[str, object] | None = None,
) -> dict[str, int]:
    """Live path: one request per job, at most ``concurrency`` in flight."""
    checkpoint = JsonlCheckpoint(checkpoint_path)
    before = len(checkpoint.done)
    info = {"batch": False, **(run_info or {})}
    by_qid = {it.qid: it for it in items}
    failed = asyncio.run(_generate(jobs, by_qid, corpus, backend, checkpoint, concurrency, info))
    return {
        "planned": len(jobs),
        "already_done": before,
        "written": len(checkpoint.done) - before,
        "failed": failed,
    }


def run_generation_batch(
    jobs: Sequence[GenerationJob],
    items: Sequence[QAItem],
    corpus: Corpus,
    model: str,
    max_tokens: int,
    effort: str | None,
    checkpoint_path: str | Path,
    state_path: str | Path,
    run_info: Mapping[str, object] | None = None,
    client: object = None,
    poll_seconds: float = 60.0,
) -> dict:
    """Batch path (Anthropic Message Batches): same jobs, same checkpoint format."""
    from .anthropic_backend import run_batch

    checkpoint = JsonlCheckpoint(checkpoint_path)
    before = len(checkpoint.done)
    by_qid = {it.qid: it for it in items}
    by_key = {job.key: job for job in jobs}
    prompts = {job.key: job_prompt(job, by_qid, corpus) for job in jobs}
    info = {"batch": True, **(run_info or {})}

    def on_result(key: str, completion: Completion) -> None:
        if key in by_key and key not in checkpoint:
            checkpoint.write(answer_record(by_key[key], prompts[key], completion, info))

    summary = run_batch(
        [(job.key, prompts[job.key]) for job in jobs],
        model,
        max_tokens,
        effort,
        state_path,
        on_result,
        is_done=checkpoint.__contains__,
        client=client,
        poll_seconds=poll_seconds,
    )
    return {
        "planned": len(jobs),
        "already_done": before,
        "written": len(checkpoint.done) - before,
        "missing": sum(job.key not in checkpoint for job in jobs),
        **summary,
    }
