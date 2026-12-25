"""Generator and judge backends, tested offline with fake clients (no network)."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from gizirag.config import EndpointConfig, ModelPrice, load_config
from gizirag.data import Chunk, Corpus, QAItem
from gizirag.generation import costs
from gizirag.generation.anthropic_backend import (
    CUSTOM_ID_PATTERN,
    AnthropicBackend,
    from_custom_id,
    request_params,
    to_custom_id,
)
from gizirag.generation.backends import Completion, OpenAICompatibleBackend, model_family
from gizirag.generation.runner import GenerationJob, run_generation, run_generation_batch
from gizirag.pipeline import check_judge_independence

ROOT = Path(__file__).resolve().parents[1]


def _message(text="Jawaban.", stop="end_turn", model="claude-test", tokens=(100, 40)):
    return SimpleNamespace(
        model=model,
        stop_reason=stop,
        usage=SimpleNamespace(input_tokens=tokens[0], output_tokens=tokens[1]),
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=f"  {text} "),
        ],
    )


class FakeAsyncMessages:
    def __init__(self):
        self.calls = []

    async def create(self, **params):
        self.calls.append(params)
        return _message()


class FakeBatches:
    """Mimics client.messages.batches: create, retrieve (ends after one poll), results."""

    def __init__(self, fail_ids=()):
        self.created = []
        self.fail_ids = set(fail_ids)
        self.polls = 0

    def create(self, requests):
        batch_id = f"msgbatch_{len(self.created)}"
        self.created.append((batch_id, requests))
        return SimpleNamespace(id=batch_id)

    def retrieve(self, batch_id):
        self.polls += 1
        return SimpleNamespace(processing_status="ended" if self.polls > 1 else "in_progress")

    def results(self, batch_id):
        requests = dict(self.created)[batch_id]
        for r in requests:
            if r["custom_id"] in self.fail_ids:
                result = SimpleNamespace(type="errored", error="overloaded")
            else:
                result = SimpleNamespace(type="succeeded", message=_message())
            yield SimpleNamespace(custom_id=r["custom_id"], result=result)


def _fake_client(batches):
    return SimpleNamespace(messages=SimpleNamespace(batches=batches))


@pytest.fixture
def tiny():
    corpus = Corpus([Chunk(0, "laporan a", 1, 0, "teks satu"), Chunk(1, "laporan a", 1, 1, "dua")])
    items = [QAItem(1, "laporan a", 1, 0, "Apa tujuan diet?", "acuan", "teks satu", "tujuan_diet")]
    jobs = [
        GenerationJob(1, "S0", 0, 0, ()),
        GenerationJob(1, "S1", 1, 0, (0,)),
        GenerationJob(1, "S1", 3, 2, (0, 1)),
    ]
    return corpus, items, jobs


def test_custom_id_round_trip_matches_the_batch_api_pattern():
    for key in ("12|S1|k3|r0", "910|S3|k0|r0", "5|S2|k5|r2"):
        custom_id = to_custom_id(key)
        assert CUSTOM_ID_PATTERN.match(custom_id)
        assert from_custom_id(custom_id) == key
    with pytest.raises(ValueError):
        to_custom_id("1|S1 k3|r0")


def test_request_has_no_sampling_parameters_and_sets_effort():
    params = request_params("claude-test", "prompt", 4096, "low")
    assert params["output_config"] == {"effort": "low"}
    assert params["messages"] == [{"role": "user", "content": "prompt"}]
    assert not {"temperature", "top_p", "top_k", "seed", "thinking"} & params.keys()
    assert "output_config" not in request_params("claude-test", "p", 10, None)


def test_anthropic_backend_keeps_text_blocks_and_usage():
    fake = SimpleNamespace(messages=FakeAsyncMessages())
    backend = AnthropicBackend("claude-test", 4096, "low", client=fake)
    completion = asyncio.run(backend.complete("Pertanyaan"))
    assert completion.text == "Jawaban."
    assert (completion.finish_reason, completion.prompt_tokens, completion.completion_tokens) == (
        "end_turn",
        100,
        40,
    )
    assert fake.messages.calls[0]["output_config"] == {"effort": "low"}


def test_batch_path_writes_the_live_format_and_resumes_without_resubmitting(tiny, tmp_path):
    corpus, items, jobs = tiny
    answers, state = tmp_path / "answers.jsonl", tmp_path / "batches.json"
    batches = FakeBatches(fail_ids={to_custom_id(jobs[2].key)})
    client = _fake_client(batches)
    run = dict(model="claude-test", max_tokens=4096, effort="low", poll_seconds=0)

    first = run_generation_batch(
        jobs, items, corpus, checkpoint_path=answers, state_path=state, client=client, **run
    )
    assert len(batches.created) == 1 and len(batches.created[0][1]) == 3
    assert first["written"] == 2 and first["missing"] == 1
    saved = json.loads(state.read_text())
    assert saved["batches"][0]["collected"] and saved["batches"][0]["failures"]

    # Second run: only the failed job is resubmitted.
    batches.fail_ids.clear()
    batches.polls = 0
    second = run_generation_batch(
        jobs, items, corpus, checkpoint_path=answers, state_path=state, client=client, **run
    )
    assert len(batches.created) == 2 and len(batches.created[1][1]) == 1
    assert second["missing"] == 0

    # Same fields as the live path.
    class FakeLive:
        model = "claude-test"

        async def complete(self, prompt):
            return Completion("x", "claude-test", "end_turn", 1, 1, 0.1)

    live = tmp_path / "live.jsonl"
    run_generation(jobs[:1], items, corpus, FakeLive(), live, 1)
    batch_record = json.loads(answers.read_text().splitlines()[0])
    live_record = json.loads(live.read_text().splitlines()[0])
    assert batch_record.keys() == live_record.keys()
    assert batch_record["batch"] is True and batch_record["latency_s"] is None


def test_open_batch_is_polled_instead_of_resubmitted(tiny, tmp_path):
    corpus, items, jobs = tiny
    state = tmp_path / "batches.json"
    batches = FakeBatches()
    batches.created.append(("msgbatch_old", [{"custom_id": to_custom_id(j.key)} for j in jobs]))
    state.write_text(json.dumps({"batches": [{"id": "msgbatch_old", "collected": False}]}))
    result = run_generation_batch(
        jobs,
        items,
        corpus,
        "claude-test",
        4096,
        "low",
        tmp_path / "answers.jsonl",
        state,
        client=_fake_client(batches),
        poll_seconds=0,
    )
    assert len(batches.created) == 1  # nothing new was submitted
    assert result["written"] == 3 and result["submitted_now"] == 0


@pytest.fixture
def openai_stub(monkeypatch):
    """Replace the ``openai`` package, so these tests also run without the generation extra."""
    created = []

    def async_openai(**kwargs):
        created.append(kwargs)
        return SimpleNamespace()

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(AsyncOpenAI=async_openai))
    return created


def test_openai_request_parameters(openai_stub):
    official = OpenAICompatibleBackend(
        "gpt-test", "https://api.example.invalid/v1", "x", None, 2048, None, "low",
        official_api=True,
    )
    params = official.request_params("p")
    assert params["max_completion_tokens"] == 2048 and params["reasoning_effort"] == "low"
    assert "temperature" not in params and "seed" not in params and "max_tokens" not in params
    local = OpenAICompatibleBackend("m", "http://localhost:1/v1", "EMPTY", 0.0, 64, 42)
    assert local.request_params("p")["max_tokens"] == 64
    assert local.request_params("p")["temperature"] == 0.0
    assert [(c["base_url"], c["api_key"]) for c in openai_stub] == [
        ("https://api.example.invalid/v1", "x"),
        ("http://localhost:1/v1", "EMPTY"),
    ]


def test_model_family_and_judge_independence():
    assert model_family("claude-haiku-5-5") == model_family("claude-sonnet-5-5")
    assert model_family("gpt-6-luna") == model_family("o3") == "openai-gpt"
    assert model_family("Qwen/Qwen2.5-7B-Instruct") == "qwen"
    assert model_family("aisingapore/Gemma-SEA-LION-v3-9B-IT") == "google-gemma"
    answers = [{"model": "claude-haiku-5-5"}]
    check_judge_independence(answers, "gpt-6-luna")
    with pytest.raises(ValueError, match="same model family"):
        check_judge_independence(answers, "claude-sonnet-5-5")


def test_cost_accounting():
    price = ModelPrice(input=2.0, output=10.0, batch_input=1.0, batch_output=5.0)
    assert costs.usd(1_000_000, 100_000, price, batch=False) == pytest.approx(3.0)
    assert costs.usd(1_000_000, 100_000, price, batch=True) == pytest.approx(1.5)
    records = [
        {"model": "claude-test-20261001", "batch": True, "prompt_tokens": 1000,
         "completion_tokens": 200, "stop_reason": "end_turn", "answer": "a"},
        {"model": "claude-test-20261001", "batch": True, "prompt_tokens": 1000,
         "completion_tokens": 4096, "stop_reason": "max_tokens", "answer": ""},
    ]
    report = costs.summarize(records, {"claude-test": price})["claude-test-20261001"]
    assert report["stop_reasons"] == {"end_turn": 1, "max_tokens": 1}
    assert report["empty_answers"] == 1
    assert report["usd"] == pytest.approx(costs.usd(2000, 4296, price, batch=True), abs=1e-4)
    estimate = costs.estimate(["x" * 366], 600, {"claude-test": price}, ["claude-test"], False)
    assert estimate["approx_input_tokens"] == round(366 / costs.CHARS_PER_TOKEN)
    assert estimate["usd"]["claude-test"] > 0


def test_default_config_generator_and_judge():
    cfg = load_config(ROOT / "configs" / "default.yaml", root=ROOT)
    gen, judge = cfg.generation.generator, cfg.evaluation.judge
    assert gen.provider == "anthropic" and gen.temperature is None and gen.seed is None
    assert gen.use_batch and gen.max_tokens >= 4096
    assert judge.provider == "openai" and judge.temperature is None
    assert model_family(gen.model) != model_family(judge.model)
    assert {gen.model, judge.model} <= cfg.prices.keys()
    with pytest.raises(ValueError):
        EndpointConfig(model="m", provider="vertex")


def test_cli_overrides_for_pilot_judge_and_benchmark():
    from gizirag.cli import build_parser

    parser = build_parser()
    gen = parser.parse_args(["generate", "--tag", "p", "--model", "m", "--effort", "low", "--live"])
    assert (gen.model, gen.effort, gen.live) == ("m", "low", True)
    assert parser.parse_args(["judge", "--model", "gpt-x"]).model == "gpt-x"
    bench = parser.parse_args(["benchmark", "--device", "cpu", "--repeats", "3", "--tag", "cpu"])
    assert (bench.device, bench.repeats, bench.tag) == ("cpu", 3, "cpu")


def test_ragas_usage_counter_adds_up_every_judge_call():
    from gizirag.judge.ragas_eval import UsageCounter

    async def create(**kwargs):
        return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=100, completion_tokens=30))

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    counter = UsageCounter()
    counter.wrap(client)

    async def two_calls():
        await client.chat.completions.create(model="m")
        await client.chat.completions.create(model="m")

    asyncio.run(two_calls())
    assert counter.as_dict() == {"calls": 2, "input_tokens": 200, "output_tokens": 60}


def test_ragas_judge_arguments_omit_unset_temperature():
    from gizirag.judge.ragas_eval import judge_model_args

    judge = EndpointConfig(model="gpt-test", provider="openai", reasoning_effort="low")
    assert judge_model_args(judge, 1024) == {"max_tokens": 1024, "reasoning_effort": "low"}
    flex = EndpointConfig(model="gpt-test", provider="openai", service_tier="flex")
    assert judge_model_args(flex, 1024) == {"max_tokens": 1024, "service_tier": "flex"}
