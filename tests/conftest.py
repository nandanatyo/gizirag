"""Shared fixtures. Tests use synthetic text only; no patient data is stored in the repo."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gizirag.data import Chunk, Corpus

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def make_corpus(docs: dict[str, list[tuple[int, int, str]]]) -> Corpus:
    chunks = []
    for doc_id, rows in docs.items():
        for page, index, text in rows:
            chunks.append(Chunk(len(chunks), doc_id, page, index, text))
    return Corpus(chunks)


@pytest.fixture
def small_corpus() -> Corpus:
    return make_corpus(
        {
            "laporan a": [
                (
                    5,
                    0,
                    "Tujuan diet: memberikan makanan sesuai kebutuhan gizi pasien.",
                ),
                (5, 1, "Prinsip diet tinggi protein rendah garam."),
                (6, 0, "Hasil laboratorium hemoglobin rendah."),
            ],
            "laporan b": [
                (3, 0, "Skrining gizi menggunakan STRONGkids."),
                (3, 1, "Tujuan diet mencapai status gizi normal."),
            ],
        }
    )


@pytest.fixture
def chunk_dir(tmp_path: Path) -> Path:
    files = {
        "a.chunks.json": [
            {
                "pdf_name": "Laporan A.pdf",
                "page_number": 5,
                "chunk_index": 0,
                "text": "Satu dua.",
            },
            {
                "pdf_name": "Laporan A.pdf",
                "page_number": 5,
                "chunk_index": 1,
                "text": "Tiga.",
            },
            {
                "pdf_name": "Laporan A.pdf",
                "page_number": 6,
                "chunk_index": 0,
                "text": "Empat.",
            },
        ],
        "b.chunks.json": [
            {
                "pdf_name": "Laporan B Panjang.pdf",
                "page_number": 2,
                "chunk_index": 0,
                "text": "Lima.",
            },
        ],
    }
    for name, rows in files.items():
        (tmp_path / name).write_text(json.dumps(rows), encoding="utf-8")
    return tmp_path
