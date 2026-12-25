"""Small, dependency-free helpers for reading and writing experiment files."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def read_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_default)


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return
    with open(path, "rb") as f:
        for raw in f:
            if not raw.strip():
                continue
            try:
                record = json.loads(raw.decode("utf-8"))
            except ValueError:  # invalid JSON, or a cut multi-byte character
                if raw.endswith(b"\n"):
                    raise
                # Only the last line can lack a line break: the write was interrupted.
                logger.warning("Ignoring the incomplete last line of %s", path)
                return
            yield record


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, default=_default) + "\n")


class JsonlCheckpoint:
    """Append-only JSONL file that remembers which keys are already finished.

    Each record is flushed as soon as it is written, so an interrupted run (for
    example a disconnected Colab session) resumes from the last saved record. A last line
    that was cut off while it was being written is removed, so its key is processed again.
    """

    def __init__(self, path: str | Path, key_field: str = "key") -> None:
        self.path = Path(path)
        self.key_field = key_field
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.done: set[str] = {r[key_field] for r in read_jsonl(self.path)}
        self._repair_last_line()

    def _repair_last_line(self) -> None:
        """Make the file end with a line break, so the next record starts on its own line."""
        if not self.path.exists():
            return
        content = self.path.read_bytes()
        if not content or content.endswith(b"\n"):
            return
        start = content.rfind(b"\n") + 1
        with open(self.path, "r+b") as f:
            try:
                json.loads(content[start:].decode("utf-8"))
            except ValueError:
                f.truncate(start)
            else:  # the record is complete and only its line break is missing
                f.seek(0, 2)
                f.write(b"\n")

    def __contains__(self, key: str) -> bool:
        return key in self.done

    def write(self, record: dict[str, Any]) -> None:
        key = record[self.key_field]
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=_default) + "\n")
            f.flush()
        self.done.add(key)


def _default(obj: Any) -> Any:
    """JSON fallback for numpy scalars, arrays and paths."""
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, set):
        return sorted(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")
