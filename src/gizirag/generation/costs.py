"""Token and cost accounting for generation and judging runs.

Costs are computed from the token counts that the API returns and the price table in the
configuration (``prices``), so a run report never relies on the provider's dashboard.
Before a paid run, ``estimate`` gives a rough figure: input tokens are approximated from
the prompt length and output tokens (thinking plus answer) from an assumed average; the
pilot run replaces both with measured values.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping

from ..config import ModelPrice

# Characters per token for the prompts of this study, measured in the pilot run
# (365,533 input tokens reported by the API for 252 prompts); only used for estimates.
CHARS_PER_TOKEN = 1.83


def approx_tokens(text: str) -> int:
    return max(1, round(len(text) / CHARS_PER_TOKEN))


def usd(input_tokens: float, output_tokens: float, price: ModelPrice, batch: bool) -> float:
    rate_in, rate_out = (
        (price.batch_input, price.batch_output) if batch else (price.input, price.output)
    )
    return (input_tokens * rate_in + output_tokens * rate_out) / 1_000_000


def estimate(
    prompts: Iterable[str],
    expected_output_tokens: int,
    prices: Mapping[str, ModelPrice],
    models: Iterable[str],
    batch: bool,
) -> dict:
    """Approximate cost of sending ``prompts`` to each model in ``models``."""
    prompts = list(prompts)
    input_tokens = sum(approx_tokens(p) for p in prompts)
    output_tokens = expected_output_tokens * len(prompts)
    out: dict = {
        "requests": len(prompts),
        "approx_input_tokens": input_tokens,
        "assumed_output_tokens": output_tokens,
        "assumption": f"{CHARS_PER_TOKEN} chars per input token, "
        f"{expected_output_tokens} output tokens per answer",
        "batch_prices": batch,
        "usd": {},
    }
    for model in models:
        if model in prices:
            out["usd"][model] = round(usd(input_tokens, output_tokens, prices[model], batch), 4)
    return out


def summarize(
    records: Iterable[Mapping], prices: Mapping[str, ModelPrice], model_field: str = "model"
) -> dict:
    """Measured tokens, cost and stop reasons per model from checkpoint records."""
    tokens: dict[str, Counter] = defaultdict(Counter)
    stops: dict[str, Counter] = defaultdict(Counter)
    for r in records:
        model = r.get(model_field) or "unknown"
        batch = bool(r.get("batch", False))
        t = tokens[model]
        t["requests"] += 1
        t["batch_requests"] += batch
        t["input_tokens"] += r.get("prompt_tokens") or 0
        t["output_tokens"] += r.get("completion_tokens") or 0
        t["empty_answers"] += not (r.get("answer") or r.get("reason") or "").strip()
        price = price_for(model, prices)
        if price is not None:
            n_in, n_out = r.get("prompt_tokens") or 0, r.get("completion_tokens") or 0
            t["usd_micro"] += round(1e6 * usd(n_in, n_out, price, batch))
        stops[model][str(r.get("stop_reason"))] += 1
    report = {}
    for model, t in tokens.items():
        report[model] = {
            "requests": t["requests"],
            "batch_requests": t["batch_requests"],
            "input_tokens": t["input_tokens"],
            "output_tokens": t["output_tokens"],
            "mean_output_tokens": round(t["output_tokens"] / t["requests"], 1),
            "usd": round(t["usd_micro"] / 1e6, 4) if price_for(model, prices) else None,
            "stop_reasons": dict(stops[model]),
            "empty_answers": t["empty_answers"],
        }
    return report


def price_for(model: str, prices: Mapping[str, ModelPrice]) -> ModelPrice | None:
    """Exact id, or the configured id that the returned (possibly dated) id starts with."""
    if model in prices:
        return prices[model]
    matches = [m for m in prices if model.startswith(m)]
    return prices[max(matches, key=len)] if matches else None
