"""Checkpoint files must survive an interrupted write (synthetic records only)."""

import json

import pytest

from gizirag.io import JsonlCheckpoint, read_jsonl


def _line(key: str) -> bytes:
    return (json.dumps({"key": key, "answer": "≥ 5 g"}, ensure_ascii=False) + "\n").encode()


@pytest.mark.parametrize("cut", [b'{"key": "b", "ans', _line("b")[: _line("b").index(b"\xe2") + 1]])
def test_checkpoint_resumes_after_an_interrupted_write(tmp_path, cut):
    path = tmp_path / "answers.jsonl"
    path.write_bytes(_line("a") + cut)
    assert [r["key"] for r in read_jsonl(path)] == ["a"]
    checkpoint = JsonlCheckpoint(path)
    assert checkpoint.done == {"a"}
    checkpoint.write({"key": "b", "answer": "utuh"})
    assert [r["key"] for r in read_jsonl(path)] == ["a", "b"]


def test_complete_last_record_without_line_break_is_kept(tmp_path):
    path = tmp_path / "answers.jsonl"
    path.write_bytes(_line("a") + _line("b").rstrip(b"\n"))
    checkpoint = JsonlCheckpoint(path)
    assert checkpoint.done == {"a", "b"}
    checkpoint.write({"key": "c", "answer": ""})
    assert [r["key"] for r in read_jsonl(path)] == ["a", "b", "c"]


def test_damage_before_the_last_line_is_still_an_error(tmp_path):
    path = tmp_path / "answers.jsonl"
    path.write_bytes(b'{"key": "a"\n' + _line("b"))
    with pytest.raises(json.JSONDecodeError):
        list(read_jsonl(path))
