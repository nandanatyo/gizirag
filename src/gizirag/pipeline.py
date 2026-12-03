"""Experiment stages. Each stage reads its inputs from, and writes its results to, the
output folder, so stages can be rerun and resumed independently.
"""

from __future__ import annotations

import logging
import re
import statistics
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np
import pandas as pd
from scipy import stats as sps

from . import stats
from .anonymization import IdentifierMasker, load_identifier_list
from .config import Config
from .data import Corpus, QAItem, load_corpus, load_dataset, resolve_documents
from .generation.backends import model_family
from .gold import IDENTICAL, GoldAssignment, assign_gold, summarize
from .io import read_jsonl, write_json, write_jsonl
from .metrics.answer import bertscore, exact_match, token_f1
from .metrics.retrieval import (
    answer_coverage,
    random_recall_at_k,
    random_reciprocal_rank,
    recall_at_k,
    reciprocal_rank,
)
from .preprocessing import Preprocessor, sastrawi_stemmer
from .profiling import environment_info, latency_summary, measure, pickled_size_mb
from .ranking import RankedResult, build_result, question_rng
from .retrieval.bm25 import BM25Index, BM25Params, BM25Retriever

logger = logging.getLogger(__name__)

# Keywords checked in Tabel 4.2 (whole words; "PES" is case-sensitive).
QUESTION_KEYWORDS: dict[str, list[re.Pattern[str]]] = {
    "tujuan_diet": [re.compile(r"\btujuan\b", re.I)],
    "skrining": [re.compile(r"\bskrining\b", re.I)],
    "status_gizi": [re.compile(r"\bstatus gizi\b", re.I)],
    "prinsip_diet": [re.compile(r"\bprinsip\b", re.I)],
    "diagnosis_pes": [re.compile(r"\bdiagnos(?:a|is) gizi\b", re.I), re.compile(r"\bPES\b")],
    "biokimia": [re.compile(r"\bbiokimia\b", re.I), re.compile(r"\blaboratorium\b", re.I)],
    "syarat_diet": [re.compile(r"\bsyarat\b", re.I)],
    "pedoman_diet": [re.compile(r"\bpedoman\b", re.I), re.compile(r"\bpenuntun\b", re.I)],
}


# --------------------------------------------------------------------------- workspace
@dataclass
class Workspace:
    cfg: Config
    corpus: Corpus
    items: list[QAItem]
    gold: dict[int, GoldAssignment]
    preprocessor: Preprocessor
    anonymization: dict[str, int]
    document_mapping: dict[str, str]

    @cached_property
    def tokenized(self) -> list[list[str]]:
        return [self.preprocessor(chunk.text) for chunk in self.corpus.chunks]

    @property
    def items_by_qid(self) -> dict[int, QAItem]:
        return {item.qid: item for item in self.items}

    def gold_chunk(self, qid: int) -> int | None:
        return self.gold[qid].chunk_id


def load_workspace(cfg: Config) -> Workspace:
    corpus = load_corpus(cfg.paths.corpus_dir)
    report: dict[str, int] = {}
    if cfg.anonymize:
        masker = IdentifierMasker(
            load_identifier_list(cfg.paths.local_identifiers), cfg.placeholder
        )
        texts, counts = masker.mask_all(corpus.texts())
        corpus = corpus.with_texts(texts)
        report = dict(counts)
    items, mapping = resolve_documents(load_dataset(cfg.paths.dataset), corpus)
    stemmer = sastrawi_stemmer() if cfg.stemming else None
    return Workspace(
        cfg=cfg,
        corpus=corpus,
        items=items,
        gold=assign_gold(items, corpus),
        preprocessor=Preprocessor(min_token_length=cfg.min_token_length, stemmer=stemmer),
        anonymization=report,
        document_mapping=mapping,
    )


def select_documents(items: Sequence[QAItem], n_docs: int | None) -> list[QAItem]:
    """Keep the questions of the first ``n_docs`` documents (pilot run, Subbab 4.5.6)."""
    if not n_docs:
        return list(items)
    docs = sorted({item.doc_id for item in items})[:n_docs]
    return [item for item in items if item.doc_id in docs]


# --------------------------------------------------------------------------- validation
def stage_validate(ws: Workspace) -> dict:
    sizes = [len(ids) for ids in ws.corpus.by_doc.values()]
    words = [len(c.text.split()) for c in ws.corpus.chunks]
    differs = [
        {
            "qid": a.qid,
            "doc_id": ws.items_by_qid[a.qid].doc_id,
            "page": ws.items_by_qid[a.qid].page,
            "chunk_index": ws.items_by_qid[a.qid].chunk_index,
            "status": a.status,
            "similarity": a.similarity,
        }
        for a in ws.gold.values()
        if a.status != IDENTICAL
    ]
    summary = {
        "questions": len(ws.items),
        "question_types": dict(Counter(item.qtype for item in ws.items)),
        "dataset_documents": len(ws.document_mapping),
        "corpus_documents": len(ws.corpus.by_doc),
        "corpus_chunks": len(ws.corpus),
        "chunks_per_document": {
            "min": min(sizes),
            "median": statistics.median(sizes),
            "max": max(sizes),
        },
        "words_per_chunk": {
            "min": min(words),
            "median": statistics.median(words),
            "mean": round(statistics.mean(words), 1),
            "max": max(words),
        },
        "gold": summarize(ws.gold),
        "anonymization": ws.anonymization,
        "keyword_occurrence": keyword_occurrence(ws.items),
    }
    write_json(ws.cfg.output("validation", "summary.json"), summary)
    pd.DataFrame(differs).to_csv(ws.cfg.output("validation", "gold_not_identical.csv"), index=False)
    return summary


def keyword_occurrence(items: Iterable[QAItem]) -> dict[str, float]:
    """Share of contexts that contain the keyword of their question type (Tabel 4.2)."""
    hits: Counter = Counter()
    totals: Counter = Counter()
    for item in items:
        totals[item.qtype] += 1
        hits[item.qtype] += any(p.search(item.context) for p in QUESTION_KEYWORDS[item.qtype])
    return {qtype: round(hits[qtype] / totals[qtype], 4) for qtype in sorted(totals)}


# --------------------------------------------------------------------------- retrieval
def make_retriever(
    ws: Workspace, method: str, params: BM25Params | None = None, scope: str | None = None
):
    cfg = ws.cfg
    if method == "bm25":
        params = params or BM25Params(cfg.bm25.k1, cfg.bm25.b)
        return BM25Retriever(
            ws.corpus,
            ws.preprocessor,
            params,
            scope or cfg.bm25.statistics_scope,
            tokenized=ws.tokenized,
        )
    if method == "dense":
        from .retrieval.dense import DenseRetriever, SentenceTransformerEncoder

        encoder = SentenceTransformerEncoder(
            cfg.dense.model, cfg.dense.device, cfg.dense.max_seq_length, cfg.dense.fp16
        )
        return DenseRetriever(
            ws.corpus, encoder, cfg.dense.batch_size, cache_dir=cfg.paths.output_dir / "cache"
        )
    raise ValueError(f"Unknown retrieval method: {method}")


def retrieve_all(
    ws: Workspace, retriever, method: str, items: Sequence[QAItem] | None = None
) -> list[RankedResult]:
    items = list(items or ws.items)
    if hasattr(retriever, "encode_queries"):
        retriever.encode_queries([item.question for item in items])
    results = []
    for item in items:
        candidate_ids, scores = retriever.score_document(item.doc_id, item.question)
        results.append(
            build_result(
                item.qid,
                method,
                candidate_ids,
                scores,
                ws.gold_chunk(item.qid),
                question_rng(ws.cfg.seed, item.qid),
            )
        )
    return results


def retrieval_table(ws: Workspace, results: Sequence[RankedResult]) -> pd.DataFrame:
    """One row per question with every retrieval metric (R0, R1/R2, R7)."""
    k_values = ws.cfg.retrieval_k_values
    rows = []
    for res in results:
        item = ws.items_by_qid[res.qid]
        n = len(res.chunk_ids)
        answer_tokens = ws.preprocessor(item.answer)
        row = {
            "qid": res.qid,
            "doc_id": item.doc_id,
            "qtype": item.qtype,
            "gold_status": ws.gold[res.qid].status,
            "n_candidates": n,
            "gold_rank": res.gold_rank,
            "rr": reciprocal_rank(res.gold_rank),
            "random_rr": random_reciprocal_rank(n),
            "gold_ties": res.gold_ties,
            "gold_score_zero": res.gold_score == 0.0,
        }
        for k in k_values:
            kk = min(k, n)
            row[f"recall@{k}"] = recall_at_k(res.gold_rank, kk)
            row[f"random_recall@{k}"] = random_recall_at_k(kk, n)
            row[f"coverage@{k}"] = answer_coverage(
                answer_tokens, [ws.tokenized[i] for i in res.top(kk)]
            )
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_retrieval(table: pd.DataFrame) -> dict:
    metric_cols = [
        c
        for c in table.columns
        if c in ("rr", "random_rr") or c.startswith(("recall@", "random_recall@", "coverage@"))
    ]
    return {
        "overall": table[metric_cols].mean().round(4).to_dict(),
        "by_question_type": table.groupby("qtype")[metric_cols]
        .mean()
        .round(4)
        .to_dict(orient="index"),
        "gold_score_zero_share": round(float(table["gold_score_zero"].mean()), 4),
        "gold_tied_share": round(float((table["gold_ties"] > 0).mean()), 4),
    }


def stage_retrieve(ws: Workspace, methods: Sequence[str]) -> dict:
    out = {}
    max_k = max(ws.cfg.retrieval_k_values + ws.cfg.generation.k_values)
    for method in methods:
        results = retrieve_all(ws, make_retriever(ws, method), method)
        write_jsonl(
            ws.cfg.output("retrieval", f"rankings_{method}.jsonl"),
            (
                {
                    "qid": r.qid,
                    "method": method,
                    "top_ids": r.top(max_k),
                    "top_scores": [round(s, 6) for s in r.scores[:max_k]],
                    "gold_rank": r.gold_rank,
                    "gold_score": r.gold_score,
                    "gold_ties": r.gold_ties,
                    "n_candidates": len(r.chunk_ids),
                }
                for r in results
            ),
        )
        table = retrieval_table(ws, results)
        table.to_csv(ws.cfg.output("retrieval", f"per_question_{method}.csv"), index=False)
        out[method] = summarize_retrieval(table)
        write_json(ws.cfg.output("retrieval", f"summary_{method}.json"), out[method])
    return out


def stage_bm25_sensitivity(ws: Workspace) -> pd.DataFrame:
    """R3 (k1 x b grid, corpus statistics) and R6 (document-level statistics).

    Writes the summary (MRR and Recall@K for every retrieval K) and the per-question scores of
    every setting, so that a setting can be tested against BGE-M3 with paired tests.
    """
    rows = []
    per_question = []
    recall_cols = [f"recall@{k}" for k in ws.cfg.retrieval_k_values]
    settings = [
        (k1, b, "corpus") for k1 in ws.cfg.bm25.sensitivity_k1 for b in ws.cfg.bm25.sensitivity_b
    ]
    settings.append((ws.cfg.bm25.k1, ws.cfg.bm25.b, "document"))
    for k1, b, scope in settings:
        retriever = make_retriever(ws, "bm25", BM25Params(k1, b), scope)
        table = retrieval_table(ws, retrieve_all(ws, retriever, "bm25"))
        rows.append(
            {"k1": k1, "b": b, "scope": scope, "mrr": table["rr"].mean()}
            | {col: table[col].mean() for col in recall_cols}
        )
        per_question.append(table[["qid", "rr", *recall_cols]].assign(k1=k1, b=b, scope=scope))
    frame = pd.DataFrame(rows).round(4)
    frame.to_csv(ws.cfg.output("retrieval", "bm25_sensitivity.csv"), index=False)
    pd.concat(per_question, ignore_index=True).to_csv(
        ws.cfg.output("retrieval", "bm25_sensitivity_per_question.csv"), index=False
    )
    return frame


def load_rankings(ws: Workspace, method: str) -> dict[int, list[int]]:
    path = ws.cfg.output("retrieval", f"rankings_{method}.jsonl")
    rankings = {r["qid"]: r["top_ids"] for r in read_jsonl(path)}
    if not rankings:
        raise FileNotFoundError(f"Run the retrieval stage for '{method}' first ({path})")
    return rankings


# --------------------------------------------------------------------------- generation
def stage_generate(
    ws: Workspace,
    tag: str = "main",
    pilot_docs: int | None = None,
    dry_run: bool = False,
    model: str | None = None,
    effort: str | None = None,
    live: bool = False,
    scenarios: Sequence[str] | None = None,
) -> dict:
    """J1. ``model``, ``effort``, ``live`` and ``scenarios`` override the configuration.

    Scenario S0B (no context, no instruction to decline) is not part of the main design; it is
    run on its own tag as a supplementary closed-book reference.
    """
    from .generation import costs
    from .generation.backends import make_backend
    from .generation.runner import (
        RETRIEVAL_SCENARIOS,
        GenerationJob,
        job_prompt,
        plan_jobs,
        run_generation,
        run_generation_batch,
        stratified_subset,
    )

    g = ws.cfg.generation
    endpoint = g.generator
    if model is not None:
        endpoint = replace(endpoint, model=model)
    if effort is not None:
        endpoint = replace(endpoint, effort=effort)
    if live:
        endpoint = replace(endpoint, use_batch=False)
    items = select_documents(ws.items, pilot_docs)
    scen = tuple(scenarios) if scenarios else tuple(g.scenarios)
    rankings = {m: load_rankings(ws, m) for s, m in RETRIEVAL_SCENARIOS.items() if s in scen}
    subset = stratified_subset(items, g.repeat_subset_fraction, ws.cfg.seed)
    jobs = plan_jobs(
        items,
        rankings,
        {it.qid: ws.gold_chunk(it.qid) for it in items},
        scen,
        g.k_values,
        g.repeats,
        subset,
    )
    if "S0B" in scen:
        jobs.extend(GenerationJob(it.qid, "S0B", 0, 0, ()) for it in items)
    path = ws.cfg.output("generation", f"answers_{tag}.jsonl")
    done = {r["key"] for r in read_jsonl(path)}
    todo = [job for job in jobs if job.key not in done]
    by_qid = {it.qid: it for it in items}
    use_batch = endpoint.provider == "anthropic" and endpoint.use_batch
    plan = {
        "tag": tag,
        "provider": endpoint.provider,
        "model": endpoint.model,
        "effort": endpoint.effort,
        "max_tokens": endpoint.max_tokens,
        "batch": use_batch,
        "questions": len(items),
        "documents": len({it.doc_id for it in items}),
        "repeat_subset": len(subset),
        "jobs": len(jobs),
        "already_done": len(jobs) - len(todo),
        "by_scenario": dict(Counter(j.scenario for j in jobs)),
        "estimate_for_remaining_jobs": costs.estimate(
            (job_prompt(job, by_qid, ws.corpus) for job in todo),
            g.expected_output_tokens,
            ws.cfg.prices,
            [m for m in ws.cfg.prices if model_family(m) == model_family(endpoint.model)],
            use_batch,
        ),
    }
    if dry_run:
        return plan
    run_info = {"provider": endpoint.provider, "effort": endpoint.effort}
    if use_batch:
        state = ws.cfg.output("generation", f"batches_{tag}.json")
        result = run_generation_batch(
            jobs,
            items,
            ws.corpus,
            endpoint.model,
            endpoint.max_tokens,
            endpoint.effort,
            path,
            state,
            run_info,
            poll_seconds=endpoint.batch_poll_seconds,
        )
    else:
        result = run_generation(
            jobs, items, ws.corpus, make_backend(endpoint), path, endpoint.concurrency, run_info
        )
    cost = costs.summarize(read_jsonl(path), ws.cfg.prices)
    write_json(ws.cfg.output("generation", f"cost_{tag}.json"), cost)
    return {**plan, **result, "cost_so_far": cost}


def load_answers(ws: Workspace, tag: str = "main") -> list[dict]:
    answers = list(read_jsonl(ws.cfg.output("generation", f"answers_{tag}.jsonl")))
    if not answers:
        raise FileNotFoundError("Run the generation stage first")
    return answers


# --------------------------------------------------------------------------- evaluation
def stage_evaluate(ws: Workspace, tag: str = "main", with_bertscore: bool = True) -> pd.DataFrame:
    items = ws.items_by_qid
    answers = load_answers(ws, tag)
    rows = [
        {
            "key": a["key"],
            "qid": a["qid"],
            "scenario": a["scenario"],
            "k": a["k"],
            "repeat": a["repeat"],
            "em": exact_match(a["answer"], items[a["qid"]].answer),
            "f1": token_f1(a["answer"], items[a["qid"]].answer),
        }
        for a in answers
    ]
    frame = pd.DataFrame(rows)
    if with_bertscore:
        ev = ws.cfg.evaluation
        scores = bertscore(
            [a["answer"] for a in answers],
            [items[a["qid"]].answer for a in answers],
            model_type=ev.bertscore_model,
            batch_size=ev.bertscore_batch_size,
        )
        frame["bertscore_p"] = scores["precision"]
        frame["bertscore_r"] = scores["recall"]
        frame["bertscore_f1"] = scores["f1"]
    frame.to_csv(ws.cfg.output("evaluation", f"answer_metrics_{tag}.csv"), index=False)
    return frame


def check_judge_independence(answers: Sequence[Mapping], judge_model: str) -> None:
    """Refuse a judge from the same model family as any generator in the answer file."""
    judge_family = model_family(judge_model)
    generators = {a.get("model") or "" for a in answers}
    clashes = sorted(m for m in generators if model_family(m) == judge_family)
    if clashes:
        raise ValueError(
            f"Judge {judge_model!r} is in the same model family ({judge_family}) as the "
            f"generator {clashes}; use a judge from another family (self-enhancement bias)"
        )


def stage_judge(ws: Workspace, tag: str = "main", model: str | None = None) -> dict:
    """J5. ``model`` runs a second judge (cross-check) into a separate file."""
    from .generation import costs
    from .generation.backends import make_backend
    from .judge.llm_judge import run_judge

    j = ws.cfg.evaluation.judge
    suffix = ""
    if model is not None and model != j.model:
        j = replace(j, model=model)
        suffix = "__" + re.sub(r"[^A-Za-z0-9.-]", "_", model)
    answers = load_answers(ws, tag)
    check_judge_independence(answers, j.model)
    path = ws.cfg.output("evaluation", f"judge_{tag}{suffix}.jsonl")
    result = run_judge(answers, ws.items_by_qid, make_backend(j), str(path), j.concurrency)
    cost = costs.summarize(read_jsonl(path), ws.cfg.prices, model_field="judge_model")
    write_json(ws.cfg.output("evaluation", f"cost_judge_{tag}{suffix}.json"), cost)
    return {**result, "judge_model": j.model, "file": path, "cost_so_far": cost}


def stage_ragas(ws: Workspace, tag: str = "main") -> dict:
    """J4. Token usage is counted on the judge client and appended to cost_ragas_<tag>.json."""
    from .generation import costs
    from .io import read_json
    from .judge.ragas_eval import METRIC_NAMES, UsageCounter, build_metrics, run_ragas

    ev = ws.cfg.evaluation
    judge = ev.judge
    if ev.ragas_service_tier is not None:
        judge = replace(judge, service_tier=ev.ragas_service_tier)
    answers = [
        a for a in load_answers(ws, tag) if a["scenario"] in ev.ragas_scenarios and a["repeat"] == 0
    ]
    check_judge_independence(answers, judge.model)
    counter = UsageCounter()
    metrics = build_metrics(
        judge, ev.ragas_embedding_model, ev.ragas_instructor_mode, counter=counter
    )
    path = ws.cfg.output("evaluation", f"ragas_{tag}.jsonl")
    start = time.perf_counter()
    result = run_ragas(
        answers, ws.items_by_qid, ws.corpus, metrics, str(path), ev.ragas_concurrency
    )
    seconds = time.perf_counter() - start
    price = costs.price_for(judge.model, ws.cfg.prices)
    usage = counter.as_dict()
    flex = judge.service_tier == "flex"  # Flex is billed at the batch rate (50 %)
    session = {
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "judge_model": judge.model,
        "service_tier": judge.service_tier,
        "answers_scored": result["pending"] - result["failed"],
        "seconds": round(seconds, 1),
        **usage,
        "usd": None
        if price is None
        else round(costs.usd(usage["input_tokens"], usage["output_tokens"], price, flex), 4),
    }
    cost_path = ws.cfg.output("evaluation", f"cost_ragas_{tag}.json")
    sessions = read_json(cost_path)["sessions"] if cost_path.exists() else []
    sessions.append(session)
    records = list(read_jsonl(path))
    nan_counts = {
        name: sum(not np.isfinite(r.get(name, np.nan)) for r in records) for name in METRIC_NAMES
    }
    write_json(
        cost_path,
        {
            "sessions": sessions,
            "usd_total": round(sum(s["usd"] or 0 for s in sessions), 4),
            "records": len(records),
            "nan_per_metric": nan_counts,
        },
    )
    return {**result, "this_session": session, "nan_per_metric": nan_counts}


# --------------------------------------------------------------------------- statistics
def _paired_report(x: np.ndarray, y: np.ndarray, docs: np.ndarray, ws: Workspace) -> dict:
    st = ws.cfg.statistics
    rand = stats.paired_randomization_test(
        x, y, st.permutations, ws.cfg.seed, st.exact_permutation_max
    )
    low, high = stats.cluster_bootstrap_ci(x - y, docs, st.bootstrap, ws.cfg.seed, st.alpha)
    return {
        "mean_a": float(np.nanmean(x)),
        "mean_b": float(np.nanmean(y)),
        "difference": rand.mean_difference,
        "p_value": rand.p_value,
        "test": rand.method,
        "t_test": stats.paired_t_test(x, y),
        "cohen_dz": stats.cohen_dz(x, y),
        "ci_cluster": [low, high],
        "n": rand.n,
    }


def _binary_report(a: np.ndarray, b: np.ndarray, docs: np.ndarray, ws: Workspace) -> dict:
    st = ws.cfg.statistics
    res = stats.mcnemar_test(a, b)
    low, high = stats.cluster_bootstrap_ci(
        a.astype(float) - b.astype(float), docs, st.bootstrap, ws.cfg.seed, st.alpha
    )
    return {
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "b": res.b,
        "c": res.c,
        "p_value": res.p_value,
        "test": "mcnemar_exact" if res.exact else "mcnemar_chi2",
        "statistic": res.statistic,
        "odds_ratio": res.odds_ratio,
        "ci_cluster": [low, high],
        "n": int(a.size),
    }


def _apply_holm(family: dict, alpha: float) -> dict:
    adjusted = stats.holm({name: r["p_value"] for name, r in family.items()}, alpha)
    for name, r in family.items():
        r.update(p_holm=adjusted[name]["p_holm"], reject_h0=adjusted[name]["reject"])
    return family


def _design_effect(diff: np.ndarray, docs: np.ndarray, alpha: float) -> dict:
    icc = stats.icc1(diff, docs)
    m = len(diff) / len(np.unique(docs))
    n_eff = stats.effective_sample_size(len(diff), m, icc)
    return {
        "icc": icc,
        "mean_cluster_size": m,
        "n_effective": n_eff,
        "min_detectable_dz": stats.minimum_detectable_dz(n_eff, alpha),
    }


def retrieval_statistics(
    ws: Workspace, a: str = "bm25", b: str = "dense", identical_only: bool = False
) -> dict:
    ta = pd.read_csv(ws.cfg.output("retrieval", f"per_question_{a}.csv"))
    tb = pd.read_csv(ws.cfg.output("retrieval", f"per_question_{b}.csv"))
    merged = ta.merge(tb, on=["qid", "doc_id", "qtype", "gold_status"], suffixes=("_a", "_b"))
    if identical_only:
        merged = merged[merged["gold_status"] == IDENTICAL]
    docs = merged["doc_id"].to_numpy()
    alpha = ws.cfg.statistics.alpha
    family = {"mrr": _paired_report(merged["rr_a"].to_numpy(), merged["rr_b"].to_numpy(), docs, ws)}
    for k in ws.cfg.retrieval_k_values:
        family[f"recall@{k}"] = _binary_report(
            merged[f"recall@{k}_a"].to_numpy(bool), merged[f"recall@{k}_b"].to_numpy(bool), docs, ws
        )
    per_doc = merged.groupby("doc_id")[["rr_a", "rr_b"]].mean()
    per_type = merged.groupby("qtype")[["rr_a", "rr_b"]].mean()
    return {
        "comparison": f"{a} vs {b}",
        "family": _apply_holm(family, alpha),
        "design_effect": _design_effect((merged["rr_a"] - merged["rr_b"]).to_numpy(), docs, alpha),
        "document_average_mrr": _paired_report(
            per_doc["rr_a"].to_numpy(), per_doc["rr_b"].to_numpy(), per_doc.index.to_numpy(), ws
        ),
        "by_question_type": per_type.round(4).to_dict(orient="index"),
    }


def _answer_robustness(
    a: pd.DataFrame, b: pd.DataFrame, docs: np.ndarray, metrics: Sequence[str], ws: Workspace
) -> dict:
    """Design effect and document-average check of Subbab 4.5.5 for one K.

    ``a`` and ``b`` hold the same questions in the same order. For every metric the ICC(1) of
    the paired difference gives the effective sample size, and the paired test is repeated on
    scores averaged per document (one Holm family over the metrics).
    """
    alpha = ws.cfg.statistics.alpha
    design: dict = {}
    per_document: dict = {}
    for m in metrics:
        x, y = a[m].to_numpy(float), b[m].to_numpy(float)
        keep = ~(np.isnan(x) | np.isnan(y))
        if not keep.any():
            continue
        design[m] = _design_effect(x[keep] - y[keep], docs[keep], alpha)
        means = (
            pd.DataFrame({"doc": docs[keep], "a": x[keep], "b": y[keep]})
            .groupby("doc")[["a", "b"]]
            .mean()
        )
        per_document[m] = _paired_report(
            means["a"].to_numpy(), means["b"].to_numpy(), means.index.to_numpy(), ws
        )
    return {"design_effect": design, "document_average": _apply_holm(per_document, alpha)}


def answer_statistics(ws: Workspace, tag: str = "main") -> dict:
    """S1 vs S2 at every K; one Holm family per K (repeat 0 only)."""
    frame = pd.read_csv(ws.cfg.output("evaluation", f"answer_metrics_{tag}.csv"))
    for name, columns in (
        ("judge", ["score"]),
        ("ragas", ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]),
    ):
        records = list(read_jsonl(ws.cfg.output("evaluation", f"{name}_{tag}.jsonl")))
        if records:
            extra = pd.DataFrame(records)[["key", *columns]]
            if name == "judge":
                extra = extra.rename(columns={"score": "judge"})
            frame = frame.merge(extra, on="key", how="left")
    metrics = [
        m
        for m in (
            "f1",
            "bertscore_f1",
            "faithfulness",
            "answer_relevancy",
            "context_precision",
            "context_recall",
            "judge",
        )
        if m in frame
    ]
    docs_by_qid = {it.qid: it.doc_id for it in ws.items}
    main = frame[frame["repeat"] == 0]
    out = {}
    robustness = {}
    for k in ws.cfg.generation.k_values:
        s1 = main[(main["scenario"] == "S1") & (main["k"] == k)].set_index("qid")
        s2 = main[(main["scenario"] == "S2") & (main["k"] == k)].set_index("qid")
        qids = s1.index.intersection(s2.index)
        docs = np.array([docs_by_qid[q] for q in qids])
        family = {
            m: _paired_report(
                s1.loc[qids, m].to_numpy(float), s2.loc[qids, m].to_numpy(float), docs, ws
            )
            for m in metrics
            if s1[m].notna().any()
        }
        out[f"k={k}"] = _apply_holm(family, ws.cfg.statistics.alpha)
        robustness[f"k={k}"] = _answer_robustness(
            s1.loc[qids], s2.loc[qids], docs, list(family), ws
        )
    reference = {
        s: main[main["scenario"] == s][metrics].mean().round(4).to_dict()
        for s in ("S0", "S3")
        if (main["scenario"] == s).any()
    }
    repeated = frame.loc[frame["repeat"] > 0, "qid"]
    repeats = frame[frame["qid"].isin(repeated) & frame["scenario"].isin(["S1", "S2"])]
    variation = (
        repeats.groupby(["scenario", "k", "qid"])[metrics]
        .std()
        .groupby(["scenario", "k"])
        .mean()
        .round(4)
    )
    return {
        "by_k": out,
        "robustness_by_k": robustness,
        "reference_scenarios": reference,
        "repeat_variation_mean_sd": {
            f"{s}|k{k}": v for (s, k), v in variation.to_dict(orient="index").items()
        },
    }


def stage_statistics(ws: Workspace, tag: str = "main") -> dict:
    result = {
        "retrieval": retrieval_statistics(ws),
        "retrieval_identical_gold_only": retrieval_statistics(ws, identical_only=True),
    }
    bm25 = pd.read_csv(ws.cfg.output("retrieval", "per_question_bm25.csv"))
    occurrence = keyword_occurrence(ws.items)
    mrr_by_type = bm25.groupby("qtype")["rr"].mean()
    types = sorted(occurrence)
    rho = sps.spearmanr([occurrence[t] for t in types], [mrr_by_type[t] for t in types])
    result["bm25_keyword_spearman"] = {
        "rho": float(rho.statistic),
        "p_value": float(rho.pvalue),
        "n_types": len(types),
    }
    try:
        result["answers"] = answer_statistics(ws, tag)
    except FileNotFoundError:
        logger.info("Answer metrics not found; only retrieval statistics were computed")
    write_json(ws.cfg.output("statistics", f"statistics_{tag}.json"), result)
    return result


# --------------------------------------------------------------------------- benchmark
def stage_benchmark(
    ws: Workspace,
    methods: Sequence[str],
    device: str | None = None,
    repeats: int | None = None,
    tag: str = "main",
) -> dict:
    """K1 index build time, K2 query latency, K3 index size, K4 memory.

    ``device`` overrides ``dense.device`` so that BGE-M3 can also be measured on the CPU,
    the only hardware on which both methods run in full. K4 is reported as the peak
    resident memory of the whole process and as the increase during the measured block,
    which excludes the corpus and libraries loaded before it.
    """
    cfg = ws.cfg
    dense_device = device or cfg.dense.device
    repeats = repeats or cfg.benchmark_repeats
    report: dict = {"environment": environment_info(), "repeats": repeats, "tag": tag}
    name = "benchmark.json" if tag == "main" else f"benchmark_{tag}.json"
    queries = ws.items[cfg.benchmark_warmup :]
    for method in methods:
        runs = []
        used_device = "cpu"
        for _ in range(repeats):
            run_started = time.strftime("%Y-%m-%dT%H:%M:%S")
            if method == "bm25":
                with measure() as build:
                    tokenized = [ws.preprocessor(c.text) for c in ws.corpus.chunks]
                    index = BM25Index(tokenized, BM25Params(cfg.bm25.k1, cfg.bm25.b))
                size_mb = pickled_size_mb(
                    {"tf": index.term_freqs, "len": index.lengths, "df": index.doc_freq}
                )
                retriever = BM25Retriever(
                    ws.corpus,
                    ws.preprocessor,
                    BM25Params(cfg.bm25.k1, cfg.bm25.b),
                    "corpus",
                    tokenized=tokenized,
                )

                def score(item, r=retriever):
                    return r.score_document(item.doc_id, item.question)
            else:
                from .retrieval.dense import FlatIPIndex, SentenceTransformerEncoder

                encoder = SentenceTransformerEncoder(
                    cfg.dense.model, dense_device, cfg.dense.max_seq_length, cfg.dense.fp16
                )
                used_device = encoder.device
                with measure() as build:
                    vectors = encoder.encode(ws.corpus.texts(), cfg.dense.batch_size)
                    flat = FlatIPIndex(vectors)
                size_mb = flat.size_bytes() / 2**20

                def score(item, e=encoder, f=flat):
                    query = e.encode([item.question], 1)[0]  # no cache: full query cost
                    return item, f.search_subset(query, ws.corpus.doc_chunk_ids(item.doc_id))

            latencies = []
            with measure() as search:
                for i, item in enumerate(ws.items):
                    start = time.perf_counter()
                    _, scores = score(item)
                    build_result(
                        item.qid,
                        method,
                        ws.corpus.doc_chunk_ids(item.doc_id),
                        np.asarray(scores),
                        None,
                        question_rng(cfg.seed, item.qid),
                    )
                    if i >= cfg.benchmark_warmup:
                        latencies.append(time.perf_counter() - start)
            runs.append(
                {
                    "started_at": run_started,
                    "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "build_seconds": build.seconds,
                    "build_peak_rss_mb": build.peak_rss_mb,
                    "build_rss_increase_mb": build.rss_increase_mb,
                    "build_cuda_peak_mb": build.cuda_peak_mb,
                    "index_size_mb": size_mb,
                    "search_peak_rss_mb": search.peak_rss_mb,
                    "search_rss_increase_mb": search.rss_increase_mb,
                    "latency": latency_summary(latencies),
                }
            )
            report[method] = {
                "device": used_device,
                "fp16": bool(method == "dense" and cfg.dense.fp16 and used_device == "cuda"),
                "runs": runs,
                "queries_timed": len(queries),
                "build_seconds_mean": float(np.mean([r["build_seconds"] for r in runs])),
                "latency_median_ms_mean": float(
                    np.mean([r["latency"]["median_ms"] for r in runs])
                ),
            }
            # Written after every repeat, so an interrupted long run keeps the finished repeats.
            write_json(cfg.output("benchmark", name), report)
    return report
