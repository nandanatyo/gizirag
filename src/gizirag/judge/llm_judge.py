"""LLM-as-judge with the 1-5 rubric of Tabel 4.16.

The judge sees the question, the reference answer and one prediction (single-answer
grading, so there is no position bias between two candidates). It is told to ignore
length and style to reduce verbosity bias, and it must come from a different model
family than the generator to reduce self-enhancement bias.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..data import QAItem
from ..generation.backends import ChatBackend, run_concurrently
from ..io import JsonlCheckpoint

RUBRIC = {
    5: "Seluruh informasi penting pada jawaban acuan tercakup dan tidak terdapat informasi "
    "yang keliru.",
    4: "Sebagian besar informasi penting tercakup dengan kekurangan kecil dan tanpa informasi "
    "keliru.",
    3: "Sebagian informasi penting tercakup, atau terdapat sedikit informasi yang tidak "
    "didukung acuan.",
    2: "Sebagian kecil informasi yang benar, disertai kekurangan besar atau informasi keliru.",
    1: "Jawaban salah, tidak relevan, atau tidak menjawab pertanyaan.",
}

JUDGE_TEMPLATE = """Anda adalah penilai jawaban sistem tanya jawab pada laporan asuhan gizi klinis.
Bandingkan JAWABAN PREDIKSI dengan JAWABAN ACUAN untuk PERTANYAAN di bawah ini.
Nilailah kesesuaian substansi jawaban dengan jawaban acuan. Abaikan panjang jawaban dan gaya \
bahasa; jawaban yang lebih panjang tidak otomatis lebih baik.

Rubrik:
{rubric}

PERTANYAAN: {question}
JAWABAN ACUAN: {reference}
JAWABAN PREDIKSI: {prediction}

Tuliskan keluaran hanya dalam format JSON berikut tanpa teks lain:
{{"skor": <bilangan bulat 1 sampai 5>, "alasan": "<satu atau dua kalimat>"}}"""


def build_judge_prompt(question: str, reference: str, prediction: str) -> str:
    rubric = "\n".join(f"{score} = {text}" for score, text in sorted(RUBRIC.items(), reverse=True))
    return JUDGE_TEMPLATE.format(
        rubric=rubric, question=question, reference=reference, prediction=prediction or "(kosong)"
    )


@dataclass(frozen=True)
class JudgeVerdict:
    score: int | None
    reason: str
    parsed: bool


def parse_verdict(text: str) -> JudgeVerdict:
    """Read the JSON verdict; fall back to the first 'skor' number if the JSON is broken."""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            score = int(data["skor"])
            if 1 <= score <= 5:
                return JudgeVerdict(score, str(data.get("alasan", "")), True)
        except (ValueError, KeyError, TypeError):
            pass
    fallback = re.search(r"skor\D{0,5}([1-5])(?!\d)", text, flags=re.IGNORECASE)
    if fallback:
        return JudgeVerdict(int(fallback.group(1)), text.strip()[:300], False)
    return JudgeVerdict(None, text.strip()[:300], False)


def run_judge(
    answers: Sequence[Mapping],
    items: Mapping[int, QAItem],
    backend: ChatBackend,
    checkpoint_path: str,
    concurrency: int = 16,
) -> dict[str, int]:
    checkpoint = JsonlCheckpoint(checkpoint_path)
    pending = [a for a in answers if a["key"] not in checkpoint]

    async def worker(answer: Mapping) -> None:
        item = items[answer["qid"]]
        completion = await backend.complete(
            build_judge_prompt(item.question, item.answer, answer["answer"])
        )
        verdict = parse_verdict(completion.text)
        checkpoint.write(
            {
                "key": answer["key"],
                "qid": answer["qid"],
                "scenario": answer["scenario"],
                "k": answer["k"],
                "repeat": answer["repeat"],
                "judge_model": completion.model,
                "score": verdict.score,
                "reason": verdict.reason,
                "parsed_json": verdict.parsed,
                "stop_reason": completion.finish_reason,
                "prompt_tokens": completion.prompt_tokens,
                "completion_tokens": completion.completion_tokens,
            }
        )

    results = asyncio.run(run_concurrently(pending, worker, concurrency, "judge"))
    return {"pending": len(pending), "failed": sum(isinstance(r, BaseException) for r in results)}
