"""Generator backend for Claude through the native Anthropic SDK.

Current Claude models reject sampling parameters (``temperature``, ``top_p``, ``top_k``)
and think adaptively before answering, so generation is not deterministic and has no
seed. The depth of thinking is fixed for a whole run with ``output_config.effort``, and
``max_tokens`` must leave room for thinking plus the answer. Only ``text`` blocks form the
answer; ``stop_reason`` and the token counts are kept so that truncated (``max_tokens``)
and declined (``refusal``) answers can be counted.

Two paths share the same request parameters: ``AnthropicBackend.complete`` sends one
request at a time (pilot runs), and ``run_batch`` sends every job through the Message
Batches API (full runs, 50 % of the standard price). Batch ids are written to a state
file right after submission, so an interrupted run resumes by polling the same batch
instead of paying for it twice.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from .backends import Completion

logger = logging.getLogger(__name__)

# Allowed by the Message Batches API: 1 to 64 letters, digits, "_" or "-".
CUSTOM_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
MAX_REQUESTS_PER_BATCH = 100_000


def to_custom_id(key: str) -> str:
    """Map a job key such as ``12|S1|k3|r0`` to the batch-safe id ``q12_S1_k3_r0``."""
    custom_id = "q" + key.replace("|", "_")
    if not CUSTOM_ID_PATTERN.match(custom_id):
        raise ValueError(f"Job key {key!r} cannot be used as a batch custom_id")
    return custom_id


def from_custom_id(custom_id: str) -> str:
    return custom_id[1:].replace("_", "|")


def request_params(model: str, prompt: str, max_tokens: int, effort: str | None) -> dict:
    """One user message, no sampling parameters, thinking left at the adaptive default."""
    params: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if effort is not None:
        params["output_config"] = {"effort": effort}
    return params


def completion_from_message(message: Any, latency_s: float | None) -> Completion:
    text = "".join(block.text for block in message.content if block.type == "text")
    return Completion(
        text=text.strip(),
        model=message.model,
        finish_reason=message.stop_reason,
        prompt_tokens=message.usage.input_tokens,
        completion_tokens=message.usage.output_tokens,  # thinking is billed as output
        latency_s=latency_s,
    )


class AnthropicBackend:
    def __init__(
        self,
        model: str,
        max_tokens: int = 4096,
        effort: str | None = None,
        api_key: str | None = None,
        client: Any = None,
        timeout_s: float = 300.0,
        max_retries: int = 5,
    ) -> None:
        if client is None:
            from anthropic import AsyncAnthropic

            # api_key=None lets the SDK read ANTHROPIC_API_KEY from the environment.
            client = AsyncAnthropic(api_key=api_key, timeout=timeout_s, max_retries=max_retries)
        self.model = model
        self.max_tokens = max_tokens
        self.effort = effort
        self.client = client

    async def complete(self, prompt: str) -> Completion:
        start = time.perf_counter()
        message = await self.client.messages.create(
            **request_params(self.model, prompt, self.max_tokens, self.effort)
        )
        return completion_from_message(message, time.perf_counter() - start)


# --------------------------------------------------------------------------- batches
def _load_state(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"batches": []}


def _save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def _collect(
    client: Any,
    batch: dict,
    on_result: Callable[[str, Completion], None],
    poll_seconds: float,
    sleep: Callable[[float], None],
) -> None:
    """Wait for one batch to end and hand every succeeded answer to ``on_result``."""
    while True:
        status = client.messages.batches.retrieve(batch["id"])
        if status.processing_status == "ended":
            break
        logger.info("Batch %s: %s", batch["id"], status.processing_status)
        sleep(poll_seconds)
    counts: dict[str, int] = {}
    failures = []
    for entry in client.messages.batches.results(batch["id"]):
        kind = entry.result.type
        counts[kind] = counts.get(kind, 0) + 1
        if kind == "succeeded":
            completion = completion_from_message(entry.result.message, None)
            on_result(from_custom_id(entry.custom_id), completion)
        else:  # errored, canceled or expired: not written, so the next run resubmits it
            error = getattr(entry.result, "error", None)
            failures.append({"custom_id": entry.custom_id, "type": kind, "error": str(error)[:300]})
    batch.update(collected=True, result_counts=counts, failures=failures)


def run_batch(
    requests: Sequence[tuple[str, str]],
    model: str,
    max_tokens: int,
    effort: str | None,
    state_path: str | Path,
    on_result: Callable[[str, Completion], None],
    is_done: Callable[[str], bool],
    client: Any = None,
    poll_seconds: float = 60.0,
    sleep: Callable[[float], None] = time.sleep,
    max_requests: int = MAX_REQUESTS_PER_BATCH,
) -> dict:
    """Generate ``(key, prompt)`` pairs through the Message Batches API.

    Batches recorded in the state file but not yet collected are polled first; only keys
    that are still missing afterwards are submitted as new batches.
    """
    if client is None:
        from anthropic import Anthropic

        client = Anthropic()
    state_path = Path(state_path)
    state = _load_state(state_path)

    def collect_open() -> None:
        for batch in state["batches"]:
            if not batch.get("collected"):
                _collect(client, batch, on_result, poll_seconds, sleep)
                _save_state(state_path, state)

    collect_open()
    pending = [(key, prompt) for key, prompt in requests if not is_done(key)]
    for start in range(0, len(pending), max_requests):
        chunk = pending[start : start + max_requests]
        batch = client.messages.batches.create(
            requests=[
                {
                    "custom_id": to_custom_id(key),
                    "params": request_params(model, prompt, max_tokens, effort),
                }
                for key, prompt in chunk
            ]
        )
        state["batches"].append(
            {
                "id": batch.id,
                "model": model,
                "effort": effort,
                "max_tokens": max_tokens,
                "n_requests": len(chunk),
                "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "collected": False,
            }
        )
        _save_state(state_path, state)  # before waiting, so a crash cannot lose the id
        logger.info("Submitted batch %s with %d requests", batch.id, len(chunk))
    collect_open()
    totals: dict[str, int] = {}
    for batch in state["batches"]:
        for kind, n in batch.get("result_counts", {}).items():
            totals[kind] = totals.get(kind, 0) + n
    return {
        "submitted_now": len(pending),
        "batches": [b["id"] for b in state["batches"]],
        "result_counts_all_batches": totals,
    }
