"""Small local web page for the RAG system: ask a question, read the answer.

Usage (from the repository root):
    python scripts/demo_ui.py                 # opens http://127.0.0.1:8000
    python scripts/demo_ui.py --port 8080 --no-browser

The page uses the same corpus, retrievers, prompt and generator settings as the
experiment (configs/default.yaml); nothing is written to ``outputs/``. Answers come from
the generator live (needs ANTHROPIC_API_KEY, one paid request per method) or, for the
questions of the dataset, from the answers stored by the experiment, which needs neither
a key nor an internet connection. The server only listens on this computer, and reports
are shown by number because their file names may identify a hospital or a person.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import threading
import time
import webbrowser
from collections import defaultdict
from collections.abc import Awaitable, Callable, Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from gizirag.anonymization import IdentifierMasker, load_identifier_list
from gizirag.config import Config, load_config
from gizirag.data import QUESTION_TYPES, QAItem
from gizirag.generation.anthropic_backend import AnthropicBackend
from gizirag.generation.backends import Completion
from gizirag.generation.costs import price_for, usd
from gizirag.generation.prompts import build_prompt
from gizirag.io import read_jsonl
from gizirag.pipeline import Workspace, load_workspace, make_retriever
from gizirag.ranking import build_result, question_rng

logger = logging.getLogger("demo_ui")

PAGE = Path(__file__).with_name("demo_ui.html")
SCENARIOS = {"bm25": "S1", "dense": "S2"}
MAX_QUESTION_CHARS = 500
MAX_BODY_BYTES = 10_000

Generate = Callable[[Sequence[str]], Awaitable[list[Completion | BaseException]]]


class RequestError(ValueError):
    """Invalid input; the message is shown to the user."""


def live_generate(cfg: Config) -> Generate:
    """Send the prompts to the generator of the experiment, one request per prompt."""
    endpoint = cfg.generation.generator

    async def generate(prompts: Sequence[str]) -> list[Completion | BaseException]:
        # Short timeout and one retry: during a demo a quick error is better than a long wait.
        backend = AnthropicBackend(
            endpoint.model,
            endpoint.max_tokens,
            endpoint.effort,
            api_key=endpoint.api_key(),
            timeout_s=60.0,
            max_retries=1,
        )
        async with backend.client:
            return await asyncio.gather(
                *(backend.complete(p) for p in prompts), return_exceptions=True
            )

    return generate


class DemoSystem:
    def __init__(
        self,
        ws: Workspace,
        retrievers: Mapping[str, object],
        generate: Generate | None,
        stored: Mapping[str, Mapping] | None = None,
    ) -> None:
        self.ws = ws
        self.retrievers = retrievers
        self.generate = generate
        self.stored = stored or {}
        self.reports = sorted(ws.corpus.by_doc)
        # A few reports have the same question more than once, each with its own gold chunk.
        self.items: dict[tuple[str, str], list[QAItem]] = defaultdict(list)
        for item in ws.items:
            self.items[item.doc_id, item.question].append(item)
        self.masker = IdentifierMasker(
            load_identifier_list(ws.cfg.paths.local_identifiers), ws.cfg.placeholder
        )
        self._lock = threading.Lock()  # one query at a time on the embedding model

    def info(self) -> dict:
        return {
            "model": self.ws.cfg.generation.generator.model,
            "live": self.generate is not None,
            "stored": bool(self.stored),
            "k_values": list(self.ws.cfg.generation.k_values),
            "questions": list(QUESTION_TYPES),
            "reports": [
                {
                    "number": n,
                    "chunks": len(self.ws.corpus.by_doc[doc]),
                    "questions": [
                        i for i, q in enumerate(QUESTION_TYPES) if (doc, q) in self.items
                    ],
                }
                for n, doc in enumerate(self.reports, start=1)
            ],
        }

    def ask(self, report: int, question: str, k: int, methods: Sequence[str], source: str) -> dict:
        question = question.strip() if isinstance(question, str) else ""
        if not question:
            raise RequestError("Tulis pertanyaannya dulu.")
        if len(question) > MAX_QUESTION_CHARS:
            raise RequestError(f"Pertanyaan maksimum {MAX_QUESTION_CHARS} karakter.")
        if type(report) is not int or not 1 <= report <= len(self.reports):
            raise RequestError("Laporan tidak ditemukan.")
        if k not in self.ws.cfg.generation.k_values:
            raise RequestError("Nilai K tidak tersedia.")
        if not methods or any(m not in self.retrievers for m in methods):
            raise RequestError("Metode tidak tersedia.")
        if source not in {"live", "stored"}:
            raise RequestError("Sumber jawaban tidak tersedia.")

        methods = [m for m in self.retrievers if m in methods]  # no duplicates, fixed order
        doc_id = self.reports[report - 1]
        items = self.items.get((doc_id, question), [])
        results = [self._retrieve(m, doc_id, question, k, items) for m in methods]
        self._answer(results, question, k, items, source)
        references = dict.fromkeys(self.masker.mask(item.answer)[0] for item in items)
        return {"references": list(references), "results": results}

    def _retrieve(self, method, doc_id, question, k, items) -> dict:
        retriever = self.retrievers[method]
        with self._lock:
            start = time.perf_counter()
            if hasattr(retriever, "encoder"):
                # Encoding is part of the latency, so it runs for every request. The dataset
                # questions keep the vectors of ``load_system`` (encoded together, as in the
                # experiment): fp16 rounding differs slightly for a question encoded alone.
                vector = retriever.encoder.encode([question])[0]
                retriever._query_cache.setdefault(question, vector)
            candidates, scores = retriever.score_document(doc_id, question)
            elapsed = time.perf_counter() - start
        # Same seed per question as the experiment, so tied scores get the same order.
        qid = items[0].qid if items else 0
        ranked = build_result(
            qid, method, candidates, scores, None, question_rng(self.ws.cfg.seed, qid)
        )
        gold = {self.ws.gold_chunk(item.qid) for item in items}
        ranks = [rank for rank, cid in enumerate(ranked.chunk_ids, start=1) if cid in gold]
        chunks = self.ws.corpus.chunks
        return {
            "method": method,
            "search_ms": round(elapsed * 1000, 2),
            "gold_ranks": ranks,
            "chunks": [
                {
                    "id": cid,
                    "page": chunks[cid].page,
                    "score": round(score, 4),
                    "text": chunks[cid].text,
                    "gold": cid in gold,
                }
                for cid, score in zip(ranked.top(k), ranked.scores, strict=False)
            ],
        }

    def _answer(self, results, question, k, items, source) -> None:
        if source == "live" and self.generate is not None:
            prompts = [build_prompt(question, [c["text"] for c in r["chunks"]]) for r in results]
            for result, reply in zip(results, asyncio.run(self.generate(prompts)), strict=True):
                if isinstance(reply, BaseException):
                    logger.warning("Generator failed: %s: %s", type(reply).__name__, reply)
                    rejected = getattr(reply, "status_code", None) in (401, 403)
                    result["error"] = (
                        "API key ditolak, periksa ANTHROPIC_API_KEY."
                        if rejected
                        else "LLM tidak dapat dihubungi."
                    )
                else:
                    result["answer"] = self._live_answer(reply)
        elif source == "live":
            for result in results:
                result["error"] = "API key LLM belum diatur."
        for result in results:
            if "answer" not in result:
                self._add_stored(result, k, items, source)

    def _live_answer(self, reply: Completion) -> dict:
        price = price_for(reply.model, self.ws.cfg.prices)
        tokens_in, tokens_out = reply.prompt_tokens or 0, reply.completion_tokens or 0
        return {
            "source": "live",
            "text": reply.text,
            "truncated": reply.finish_reason == "max_tokens",
            "seconds": round(reply.latency_s or 0.0, 2),
            "tokens": tokens_in + tokens_out,
            "usd": usd(tokens_in, tokens_out, price, batch=False) if price else None,
        }

    def _add_stored(self, result: dict, k: int, items: Sequence[QAItem], source: str) -> None:
        scenario = SCENARIOS[result["method"]]
        record = self.stored.get(f"{items[0].qid}|{scenario}|k{k}|r0") if items else None
        # Never pair a stored answer with chunks other than the ones it was written from.
        if record and list(record["context_ids"]) == [c["id"] for c in result["chunks"]]:
            result["answer"] = {
                "source": "stored",
                "text": record["answer"],
                "date": str(record.get("created_at", ""))[:10],
                "tokens": (record.get("prompt_tokens") or 0)
                + (record.get("completion_tokens") or 0),
            }
        elif source == "stored":
            result["error"] = "Pertanyaan ini tidak ada pada data uji, jadi belum ada jawabannya."


def make_handler(system: DemoSystem, port: int) -> type[BaseHTTPRequestHandler]:
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send(status, body, "application/json; charset=utf-8")

        def _local(self) -> bool:
            # Other websites open in the browser must not be able to spend API credit.
            if self.headers.get("Host") in allowed_hosts:
                return True
            self._json(403, {"error": "Akses ditolak."})
            return False

        def do_GET(self) -> None:  # noqa: N802 - name required by http.server
            if not self._local():
                return
            if self.path == "/":
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/info":
                self._json(200, system.info())
            else:
                self._json(404, {"error": "Tidak ditemukan."})

        def do_POST(self) -> None:  # noqa: N802
            if not self._local():
                return
            is_json = self.headers.get("Content-Type", "").startswith("application/json")
            length = int(self.headers.get("Content-Length") or 0)
            if self.path != "/api/ask" or not is_json or length > MAX_BODY_BYTES:
                self._json(400, {"error": "Permintaan tidak valid."})
                return
            try:
                body = json.loads(self.rfile.read(length))
                answer = system.ask(
                    body.get("report"),
                    body.get("question"),
                    body.get("k"),
                    body.get("methods") or [],
                    body.get("source"),
                )
            except (RequestError, AttributeError, json.JSONDecodeError) as exc:
                message = str(exc) if isinstance(exc, RequestError) else "Permintaan tidak valid."
                self._json(400, {"error": message})
            except Exception:
                logger.exception("Request failed")
                self._json(500, {"error": "Terjadi kesalahan pada sistem. Lihat terminal."})
            else:
                self._json(200, answer)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            logger.debug(format, *args)

    return Handler


def load_system(cfg: Config) -> DemoSystem:
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    if (hub / f"models--{cfg.dense.model.replace('/', '--')}").exists():
        os.environ.setdefault("HF_HUB_OFFLINE", "1")  # cached model: no internet needed
    ws = load_workspace(cfg)
    retrievers = {method: make_retriever(ws, method) for method in SCENARIOS}
    # Encoded together like in the experiment, see ``DemoSystem._retrieve``.
    retrievers["dense"].encode_queries(list(QUESTION_TYPES))
    for _ in range(3):  # warm-up: the first single questions are slower than the rest
        retrievers["dense"].encoder.encode([next(iter(QUESTION_TYPES))])
    path = cfg.paths.output_dir / "generation" / "answers_main.jsonl"
    stored = {r["key"]: r for r in read_jsonl(path)} if path.exists() else {}
    generate = live_generate(cfg) if cfg.generation.generator.api_key() else None
    return DemoSystem(ws, retrievers, generate, stored)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    print("Memuat korpus, indeks BM25, dan model BGE-M3 (sekitar 1 sampai 2 menit)...")
    system = load_system(load_config(args.config))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(system, args.port))
    url = f"http://127.0.0.1:{args.port}"
    status = "aktif" if system.generate else "tidak aktif (ANTHROPIC_API_KEY belum diatur)"
    print(f"LLM langsung: {status}")
    print(f"Siap. Buka {url} di browser. Tekan Ctrl+C untuk berhenti.")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Selesai.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
