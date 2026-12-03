"""Experiment configuration loaded from a YAML file."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PathsConfig:
    dataset: Path
    corpus_dir: Path
    output_dir: Path
    local_identifiers: Path | None = None


@dataclass(frozen=True)
class BM25Config:
    k1: float = 1.5
    b: float = 0.75
    statistics_scope: str = "corpus"
    sensitivity_k1: tuple[float, ...] = (1.2, 1.5, 2.0)
    sensitivity_b: tuple[float, ...] = (0.5, 0.75, 1.0)


@dataclass(frozen=True)
class DenseConfig:
    model: str = "BAAI/bge-m3"
    max_seq_length: int = 8192
    batch_size: int = 32
    device: str = "auto"
    fp16: bool = True


PROVIDERS = ("anthropic", "openai", "openai_compatible")


@dataclass(frozen=True)
class ModelPrice:
    """USD per million tokens, standard and Message Batches rates."""

    input: float
    output: float
    batch_input: float
    batch_output: float


@dataclass(frozen=True)
class EndpointConfig:
    """A chat model endpoint.

    ``provider`` selects the client: ``anthropic`` (native Anthropic SDK), ``openai``
    (the OpenAI API) or ``openai_compatible`` (vLLM, Ollama or another server that speaks
    the OpenAI chat-completions protocol). ``temperature`` and ``seed`` are optional:
    ``None`` means the parameter is not sent, because current Claude models and OpenAI
    reasoning models reject or ignore sampling parameters.
    """

    model: str
    provider: str = "openai_compatible"
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    max_tokens: int = 768
    concurrency: int = 16
    temperature: float | None = None
    seed: int | None = None
    effort: str | None = None  # Anthropic output_config.effort
    reasoning_effort: str | None = None  # OpenAI reasoning_effort
    # OpenAI service tier; "flex" is slower, lower-priority processing at the batch price.
    service_tier: str | None = None
    use_batch: bool = False  # Anthropic Message Batches API (50 % price)
    batch_poll_seconds: int = 60

    def __post_init__(self) -> None:
        if self.provider not in PROVIDERS:
            raise ValueError(f"Unknown provider {self.provider!r}; expected one of {PROVIDERS}")

    def api_key(self) -> str | None:
        # Local vLLM servers accept any key; hosted APIs read it from the environment.
        value = os.environ.get(self.api_key_env)
        if value is None and self.provider == "openai_compatible":
            return "EMPTY"
        return value


@dataclass(frozen=True)
class GenerationConfig:
    generator: EndpointConfig
    scenarios: tuple[str, ...] = ("S0", "S1", "S2", "S3")
    k_values: tuple[int, ...] = (1, 3, 5)
    repeats: int = 3
    repeat_subset_fraction: float = 0.10
    # Assumed output tokens per answer (thinking + text) for the dry-run cost estimate only;
    # the pilot run replaces it with the measured value.
    expected_output_tokens: int = 600


@dataclass(frozen=True)
class EvaluationConfig:
    judge: EndpointConfig
    bertscore_model: str = "xlm-roberta-large"
    bertscore_batch_size: int = 32
    ragas_scenarios: tuple[str, ...] = ("S1", "S2")
    ragas_embedding_model: str = "intfloat/multilingual-e5-large"
    ragas_instructor_mode: str = "json"
    ragas_concurrency: int = 8
    ragas_service_tier: str | None = None  # overrides judge.service_tier for RAGAS only
    human_per_question_type: int = 5


@dataclass(frozen=True)
class StatisticsConfig:
    alpha: float = 0.05
    permutations: int = 10_000
    bootstrap: int = 10_000
    exact_permutation_max: int = 16


@dataclass(frozen=True)
class Config:
    seed: int
    paths: PathsConfig
    anonymize: bool
    placeholder: str
    min_token_length: int
    stemming: bool
    bm25: BM25Config
    dense: DenseConfig
    retrieval_k_values: tuple[int, ...]
    generation: GenerationConfig
    evaluation: EvaluationConfig
    statistics: StatisticsConfig
    benchmark_repeats: int = 5
    benchmark_warmup: int = 10
    prices: dict[str, ModelPrice] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    def output(self, *parts: str) -> Path:
        """Return a path inside the output directory, creating its parent folder."""
        path = self.paths.output_dir.joinpath(*parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _optional_int(value: Any) -> int | None:
    return None if value is None else int(value)


def _endpoint(raw: dict[str, Any], default_max_tokens: int) -> EndpointConfig:
    provider = raw.get("provider", "openai_compatible")
    default_key = "ANTHROPIC_API_KEY" if provider == "anthropic" else "OPENAI_API_KEY"
    return EndpointConfig(
        model=raw["model"],
        provider=provider,
        base_url=raw.get("base_url"),
        api_key_env=raw.get("api_key_env", default_key),
        max_tokens=int(raw.get("max_tokens", default_max_tokens)),
        concurrency=int(raw.get("concurrency", 16)),
        temperature=_optional_float(raw.get("temperature")),
        seed=_optional_int(raw.get("seed")),
        effort=raw.get("effort"),
        reasoning_effort=raw.get("reasoning_effort"),
        service_tier=raw.get("service_tier"),
        use_batch=bool(raw.get("use_batch", False)),
        batch_poll_seconds=int(raw.get("batch_poll_seconds", 60)),
    )


def _prices(raw: dict[str, Any]) -> dict[str, ModelPrice]:
    return {
        model: ModelPrice(
            float(p["input"]), float(p["output"]), float(p["batch_input"]), float(p["batch_output"])
        )
        for model, p in (raw or {}).items()
    }


def load_config(path: str | Path, root: str | Path | None = None) -> Config:
    """Load a YAML configuration; relative paths are resolved against ``root``."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    base = Path(root) if root is not None else Path.cwd()

    def resolve(value: str | None) -> Path | None:
        if value is None:
            return None
        p = Path(value)
        return p if p.is_absolute() else base / p

    p = raw["paths"]
    gen = raw["generation"]
    ev = raw["evaluation"]
    st = raw.get("statistics", {})
    bench = raw.get("benchmark", {})
    return Config(
        seed=int(raw.get("seed", 42)),
        paths=PathsConfig(
            dataset=resolve(p["dataset"]),
            corpus_dir=resolve(p["corpus_dir"]),
            output_dir=resolve(p["output_dir"]),
            local_identifiers=resolve(p.get("local_identifiers")),
        ),
        anonymize=bool(raw.get("anonymization", {}).get("enabled", True)),
        placeholder=raw.get("anonymization", {}).get("placeholder", "<RS>"),
        min_token_length=int(raw.get("preprocessing", {}).get("min_token_length", 2)),
        stemming=bool(raw.get("preprocessing", {}).get("stemming", False)),
        bm25=BM25Config(
            k1=float(raw["bm25"]["k1"]),
            b=float(raw["bm25"]["b"]),
            statistics_scope=raw["bm25"].get("statistics_scope", "corpus"),
            sensitivity_k1=tuple(raw["bm25"].get("sensitivity_k1", (1.2, 1.5, 2.0))),
            sensitivity_b=tuple(raw["bm25"].get("sensitivity_b", (0.5, 0.75, 1.0))),
        ),
        dense=DenseConfig(**raw.get("dense", {})),
        retrieval_k_values=tuple(raw.get("retrieval", {}).get("k_values", (1, 3, 5, 10))),
        generation=GenerationConfig(
            generator=_endpoint(gen["generator"], 4096),
            scenarios=tuple(gen.get("scenarios", ("S0", "S1", "S2", "S3"))),
            k_values=tuple(gen.get("k_values", (1, 3, 5))),
            repeats=int(gen.get("repeats", 3)),
            repeat_subset_fraction=float(gen.get("repeat_subset_fraction", 0.10)),
            expected_output_tokens=int(gen.get("expected_output_tokens", 600)),
        ),
        evaluation=EvaluationConfig(
            judge=_endpoint(ev["judge"], 256),
            bertscore_model=ev.get("bertscore", {}).get("model_type", "xlm-roberta-large"),
            bertscore_batch_size=int(ev.get("bertscore", {}).get("batch_size", 32)),
            ragas_scenarios=tuple(ev.get("ragas", {}).get("scenarios", ("S1", "S2"))),
            ragas_embedding_model=ev.get("ragas", {}).get(
                "embedding_model", "intfloat/multilingual-e5-large"
            ),
            ragas_instructor_mode=ev.get("ragas", {}).get("instructor_mode", "json"),
            ragas_concurrency=int(ev.get("ragas", {}).get("concurrency", 8)),
            ragas_service_tier=ev.get("ragas", {}).get("service_tier"),
            human_per_question_type=int(ev.get("human_validation", {}).get("per_question_type", 5)),
        ),
        statistics=StatisticsConfig(
            alpha=float(st.get("alpha", 0.05)),
            permutations=int(st.get("permutations", 10_000)),
            bootstrap=int(st.get("bootstrap", 10_000)),
            exact_permutation_max=int(st.get("exact_permutation_max", 16)),
        ),
        benchmark_repeats=int(bench.get("repeats", 5)),
        benchmark_warmup=int(bench.get("warmup_queries", 10)),
        prices=_prices(raw.get("prices", {})),
        raw=raw,
    )
