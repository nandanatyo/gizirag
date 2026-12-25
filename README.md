# gizirag

[![Tests](https://github.com/nandanatyo/gizirag/actions/workflows/tests.yml/badge.svg)](https://github.com/nandanatyo/gizirag/actions/workflows/tests.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**When a language model answers questions about Indonesian clinical-nutrition reports, does it
matter whether the context is found by keywords (BM25) or by embeddings (BGE-M3)?**

gizirag is a Retrieval-Augmented Generation (RAG) pipeline built to answer that question as a
controlled experiment. Both retrievers search the same report chunks and feed the same prompt
and generator; only the retriever changes. The test set is IndoNutriQA: 911 question-answer
pairs over 120 pediatric dietitian case reports.

This is the full experimental code of an undergraduate thesis at the Faculty of Computer
Science, Universitas Brawijaya. The reports, generated answers and result files are not in the
repository, because they come from patient reports.

```mermaid
flowchart LR
    R[Report chunks] --> M[Mask names of<br/>hospitals and people]
    Q[Question] --> B & D
    M --> B[BM25]
    M --> D[BGE-M3 + FAISS]
    B --> K[Top-K chunks]
    D --> K
    K --> G[Same prompt,<br/>same generator]
    B & D --> E1[Recall@K, MRR]
    G --> E2[Token F1, BERTScore,<br/>RAGAS, LLM judge]
    E1 --> S[Paired tests, Holm correction,<br/>cluster bootstrap]
    E2 --> S
```

What to look at in the code:

- **Information retrieval:** BM25 written from the equations
  ([`bm25.py`](src/gizirag/retrieval/bm25.py)) and exact dense search over the same candidates
  ([`dense.py`](src/gizirag/retrieval/dense.py)).
- **LLM engineering:** batch generation that resumes without paying twice, token and cost
  accounting, and a dry run that estimates the cost first
  ([`generation/`](src/gizirag/generation)).
- **Evaluation:** an LLM judge from a different model family than the generator, and
  a blind scoring sheet to compare it with human ratings ([`judge/`](src/gizirag/judge)).
- **Statistics:** randomization and McNemar tests, a bootstrap over whole reports, and
  effective sample size ([`stats.py`](src/gizirag/stats.py)).
- **Testing:** the suite runs offline on synthetic text, without API keys or model downloads
  ([`tests/`](tests)).

## Experimental design in short

| Level | What is measured | Main test |
|---|---|---|
| Retrieval | Recall@K and MRR for K = 1, 3, 5, 10, compared with a random-ordering baseline | McNemar (binary), paired randomization test (continuous) |
| Answer | Token F1, BERTScore, RAGAS (4 metrics), LLM-as-judge (1-5 rubric) for K = 1, 3, 5; Exact Match descriptive only | Paired randomization test, Holm correction per family |
| Cost | Index build time, query latency (median, p95), index size, memory | Descriptive |

Generation scenarios: **S0** no context, **S1** BM25 top-K, **S2** BGE-M3 top-K,
**S3** gold chunk, plus the supplementary **S0B** (no context and no instruction to decline).
Questions are nested in 120 reports, so confidence intervals use a cluster bootstrap over
reports, and ICC(1) with the effective sample size is reported.

Key implementation choices:

- **BM25 is implemented from the equations** (Lucene IDF variant) so every number can be
  traced to a hand calculation; unit tests reproduce the manual examples of the thesis.
- **Gold chunks come from the dataset key** `(document, page, chunk_index)`, never from
  lexical overlap, so the labels do not favour BM25.
- **Search is restricted to the report that is asked about.** Both methods score every
  chunk of that report: BM25 directly, BGE-M3 through a FAISS `IndexFlatIP` with an ID
  selector. The candidate sets are identical.
- **Ties are broken randomly with a per-question seed**, which matters for BM25 because
  many chunks often share a score of zero.
- **Generator:** `claude-haiku-5-5` through the native `anthropic` SDK and the Message
  Batches API, chosen in a pilot against `claude-sonnet-5-5`. Current Claude models reject
  sampling parameters, so no temperature, top_p or seed is sent; adaptive thinking runs at a
  fixed `effort: low` for every scenario. Generation is therefore not deterministic, and the
  repeats on a stratified 10% subset measure that variation.
- **Judge:** `gpt-6-luna` from OpenAI for LLM-as-judge and RAGAS, a different model family
  from the generator to avoid self-enhancement bias (enforced in code).
- **Every model call is checkpointed** to JSONL, so interrupted runs and batches resume
  without paying twice.

## Repository layout

```
configs/default.yaml        all experiment parameters, model IDs and price table
src/gizirag/
  data.py                   dataset and chunk corpus loading
  gold.py                   gold-chunk assignment and verification
  anonymization.py          masking of residual hospital and person names
  preprocessing.py          case folding, tokenization, stopwords (optional stemming)
  retrieval/bm25.py         BM25 (corpus-level or document-level statistics)
  retrieval/dense.py        BGE-M3 + FAISS exact inner-product search
  ranking.py                ranking with seeded tie-breaking
  metrics/                  Recall@K, MRR, random baseline, coverage, EM, F1, BERTScore
  generation/               prompt template, Anthropic batch backend, cost log, scenario runner
  judge/                    LLM-as-judge, RAGAS adapter, blind human validation
  stats.py                  randomization test, McNemar, cluster bootstrap, Holm, ICC
  profiling.py              time and memory measurement
  extra.py, rechunk.py,
  chunking_analysis.py      supplementary retrieval analyses (stemming, second dense model,
                            structure-based chunking)
  pipeline.py, cli.py       experiment stages and command line
scripts/run_extra.py        runs the supplementary analyses into outputs/extra/
scripts/demo_ui.py          local web page: ask a question, compare both answers
tests/                      unit tests (synthetic data) and optional real-data checks
```

`notebooks/colab_pipeline.ipynb` is an early draft for running models on Colab with vLLM.
It was not used for the reported results, which were produced locally with the commands below.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"                          # BM25, metrics, statistics, tests
pip install -e ".[dense,generation,evaluation]"  # BGE-M3, generation, BERTScore, RAGAS
pip install -e ".[stemming]"                     # only for the stemming analysis
```

Python 3.10 or newer (the thesis runs used 3.11). RAGAS is pinned to 0.4.4 because its API
changes between versions. API keys are read from the environment only:
`ANTHROPIC_API_KEY` for generation and `OPENAI_API_KEY` for the judge.

## Data

The data is **not** part of this repository and must never be committed. Place it like this:

```
data/dataset.json           question-answer pairs
data/corpus/*.chunks.json   one chunk file per report
```

Real names that the generic masking patterns miss can be listed one per line in
`configs/local_identifiers.txt` (git-ignored); see `configs/local_identifiers.example.txt`.

## Running

```bash
gizirag validate                                  # corpus, dataset and gold-chunk checks
gizirag retrieve --methods bm25 dense             # R0-R2, R5, R7
gizirag sensitivity                               # BM25 k1/b grid and statistics scope (R3, R6)
gizirag generate --pilot-docs 3 --tag pilot       # pilot (model and effort choice)
gizirag generate --dry-run                        # job count and cost estimate
gizirag generate                                  # S0-S3, all K values, via the Batch API
gizirag generate --tag s0open --scenarios S0B     # supplementary S0B
gizirag evaluate                                  # EM, F1, BERTScore
gizirag judge
gizirag ragas
gizirag human-sheet                               # blind sample for manual scoring
gizirag human-agreement
gizirag statistics
gizirag benchmark --methods bm25 dense --device cpu --tag cpu
gizirag benchmark --methods bm25 dense --device cuda --tag gpu
python scripts/run_extra.py stem                  # supplementary analyses (outputs/extra/)
python scripts/run_extra.py e5
python scripts/run_extra.py chunking
```

Outputs are written to `outputs/` (git-ignored).

## Demo page

```bash
python scripts/demo_ui.py                         # opens http://127.0.0.1:8000
```

Choose a report, type a question and compare the answers built on BM25 and BGE-M3, with the
retrieved chunks below each answer. It uses the corpus, retrievers, prompt and generator of the
experiment and needs no extra package. Live answers need `ANTHROPIC_API_KEY` and cost one
request per method; questions of the dataset can also show the stored answers offline. The page
is only reachable from the computer that runs it and is not part of the reported results.

## Reproducibility

- One seed (`seed` in the config) drives tie-breaking, sampling, permutations and bootstraps.
- Model IDs, effort level, library versions, hardware, token counts and costs are stored
  with the results. Hosted models can change on the provider side, so the run dates are
  recorded as well.

## Tests

```bash
pytest
```

The `dev` extra is enough. Tests use synthetic text only and never call the network. Checks
against the real dataset run automatically when `data/dataset.json` is present and are skipped
otherwise, and the FAISS test is skipped unless the `dense` extra is installed. GitHub Actions
runs `ruff check .` and `pytest` on Python 3.10 and 3.11.

## License

MIT, see `LICENSE`. The license covers the code only, not the research data.
