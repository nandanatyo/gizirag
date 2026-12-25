"""The demo page (scripts/demo_ui.py) on synthetic data, with a fake generator."""

from __future__ import annotations

import importlib.util
import json
import threading
import urllib.error
import urllib.request
from dataclasses import replace
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from gizirag.config import load_config
from gizirag.data import QAItem
from gizirag.generation.backends import Completion
from gizirag.gold import assign_gold
from gizirag.pipeline import Workspace, make_retriever
from gizirag.preprocessing import Preprocessor

ROOT = Path(__file__).resolve().parents[1]
QUESTION = "Apa tujuan diet pada pasien ini?"

spec = importlib.util.spec_from_file_location("demo_ui", ROOT / "scripts" / "demo_ui.py")
demo_ui = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo_ui)


class FakeGenerator:
    def __init__(self, error: Exception | None = None) -> None:
        self.prompts: list[str] = []
        self.error = error

    async def __call__(self, prompts):
        self.prompts += prompts
        reply = Completion("Jawaban **uji**.", "claude-haiku-5-5", "end_turn", 1000, 200, 0.5)
        return [self.error or reply for _ in prompts]


@pytest.fixture
def workspace(small_corpus, tmp_path):
    cfg = load_config(ROOT / "configs" / "default.yaml", root=tmp_path)
    context = small_corpus.chunks[0].text
    items = [QAItem(7, "laporan a", 5, 0, QUESTION, "Memenuhi gizi.", context, "tujuan_diet")]
    gold = assign_gold(items, small_corpus)
    return Workspace(cfg, small_corpus, items, gold, Preprocessor(), {}, {})


def make_system(ws, generate=None, stored=None):
    return demo_ui.DemoSystem(ws, {"bm25": make_retriever(ws, "bm25")}, generate, stored)


def test_live_answer_uses_the_ranked_chunks_of_the_chosen_report(workspace):
    generator = FakeGenerator()
    out = make_system(workspace, generator).ask(1, QUESTION, 1, ["bm25", "bm25"], "live")
    (result,) = out["results"]
    assert [c["id"] for c in result["chunks"]] == [0]
    assert result["chunks"][0]["gold"] and result["gold_ranks"] == [1]
    assert len(generator.prompts) == 1  # a repeated method is not paid for twice
    assert workspace.corpus.chunks[0].text in generator.prompts[0]
    assert result["answer"]["text"] == "Jawaban **uji**."
    assert result["answer"]["usd"] == pytest.approx((1000 * 0.10 + 200 * 0.50) / 1e6)
    assert out["references"] == ["Memenuhi gizi."]


def test_question_outside_the_dataset_has_no_reference(workspace):
    out = make_system(workspace, FakeGenerator()).ask(2, "skrining gizi", 1, ["bm25"], "live")
    assert out["references"] == []
    assert out["results"][0]["gold_ranks"] == []
    assert out["results"][0]["chunks"][0]["id"] == 3


def test_repeated_question_shows_every_gold_chunk(workspace):
    second = replace(workspace.items[0], qid=8, page=5, chunk_index=1, answer="Acuan kedua.")
    workspace.items.append(second)
    workspace.gold[8] = replace(workspace.gold[7], qid=8, chunk_id=1)
    out = make_system(workspace, FakeGenerator()).ask(1, QUESTION, 3, ["bm25"], "live")
    assert sum(c["gold"] for c in out["results"][0]["chunks"]) == 2
    assert out["references"] == ["Memenuhi gizi.", "Acuan kedua."]


def stored_record(context_ids):
    return {"7|S1|k1|r0": {"answer": "Tersimpan.", "context_ids": context_ids, "created_at": "x"}}


def test_stored_answer_needs_the_same_chunks(workspace):
    ok = make_system(workspace, stored=stored_record([0]))
    assert ok.ask(1, QUESTION, 1, ["bm25"], "stored")["results"][0]["answer"]["source"] == "stored"
    other = make_system(workspace, stored=stored_record([2]))
    assert "answer" not in other.ask(1, QUESTION, 1, ["bm25"], "stored")["results"][0]


def test_failed_request_falls_back_to_the_stored_answer(workspace):
    system = make_system(workspace, FakeGenerator(RuntimeError("offline")), stored_record([0]))
    result = system.ask(1, QUESTION, 1, ["bm25"], "live")["results"][0]
    assert result["error"] == "LLM tidak dapat dihubungi."
    assert result["answer"]["source"] == "stored"


def test_rejected_api_key_is_named_in_the_error(workspace):
    error = RuntimeError("invalid x-api-key")
    error.status_code = 401
    system = make_system(workspace, FakeGenerator(error), stored_record([0]))
    result = system.ask(1, QUESTION, 1, ["bm25"], "live")["results"][0]
    assert "API key ditolak" in result["error"]
    assert result["answer"]["source"] == "stored"


@pytest.mark.parametrize(
    "args",
    [
        (0, QUESTION, 1, ["bm25"], "live"),
        (True, QUESTION, 1, ["bm25"], "live"),
        (1, "  ", 1, ["bm25"], "live"),
        (1, "x" * 501, 1, ["bm25"], "live"),
        (1, QUESTION, 2, ["bm25"], "live"),
        (1, QUESTION, 1, ["lain"], "live"),
        (1, QUESTION, 1, [], "live"),
        (1, QUESTION, 1, ["bm25"], "lain"),
    ],
)
def test_invalid_input_is_rejected(workspace, args):
    with pytest.raises(demo_ui.RequestError):
        make_system(workspace, FakeGenerator()).ask(*args)


@pytest.fixture
def server(workspace):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), demo_ui.BaseHTTPRequestHandler)
    port = httpd.server_address[1]
    httpd.RequestHandlerClass = demo_ui.make_handler(make_system(workspace, FakeGenerator()), port)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{port}"
    httpd.shutdown()
    httpd.server_close()


def fetch(url, body=None, headers=None):
    data = None if body is None else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data, headers or {})) as res:
            return res.status, res.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8")


def test_http_endpoints(server):
    json_type = {"Content-Type": "application/json"}
    body = {"report": 1, "question": QUESTION, "k": 1, "methods": ["bm25"], "source": "live"}
    assert fetch(server + "/")[0] == 200
    status, info = fetch(server + "/api/info")
    assert status == 200 and "laporan a" not in info  # file names stay on the server
    status, answer = fetch(server + "/api/ask", body, json_type)
    assert status == 200 and "laporan a" not in answer
    assert json.loads(answer)["results"][0]["answer"]["source"] == "live"
    assert fetch(server + "/api/ask", {**body, "k": 9}, json_type)[0] == 400
    assert fetch(server + "/api/ask", [1], json_type)[0] == 400


def test_other_origins_cannot_spend_credit(server):
    body = {"report": 1, "question": QUESTION, "k": 1, "methods": ["bm25"], "source": "live"}
    assert fetch(server + "/api/ask", body, {"Content-Type": "text/plain"})[0] == 400
    foreign = {"Content-Type": "application/json", "Host": "example.com"}
    assert fetch(server + "/api/ask", body, foreign)[0] == 403
