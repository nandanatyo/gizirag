"""Fixed prompt template shared by every scenario (Gambar 4.5)."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

NOT_FOUND = "Informasi tidak ditemukan pada konteks"

PROMPT_TEMPLATE = (
    "Anda adalah asisten yang menjawab pertanyaan berdasarkan laporan asuhan gizi klinis. "
    "Jawablah hanya berdasarkan konteks yang diberikan. Jika jawaban tidak terdapat pada "
    f'konteks, tuliskan "{NOT_FOUND}".\n\n'
    "Konteks:\n{context}\n\n"
    "Pertanyaan: {question}\n"
    "Jawaban:"
)


def build_prompt(question: str, contexts: Sequence[str]) -> str:
    """Insert the retrieved chunks (best first) into the template.

    Scenario S0 passes an empty list, so the context section is left empty while the
    rest of the template stays identical.
    """
    context = "\n\n".join(text.strip() for text in contexts)
    return PROMPT_TEMPLATE.format(context=context, question=question)


OPEN_TEMPLATE = (
    "Anda adalah asisten yang menjawab pertanyaan tentang laporan asuhan gizi klinis. "
    "Jawablah pertanyaan berikut sebaik mungkin berdasarkan pengetahuan Anda.\n\n"
    "Pertanyaan: {question}\n"
    "Jawaban:"
)


def build_open_prompt(question: str) -> str:
    """Scenario S0B: no context and no instruction to decline (closed-book answer)."""
    return OPEN_TEMPLATE.format(question=question)


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
