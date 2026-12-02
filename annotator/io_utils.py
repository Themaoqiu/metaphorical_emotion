"""Resumable JSONL helpers: every layer reads a JSONL and writes a JSONL keyed by sample id."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional

ID_KEY = "uid"


def read_jsonl(path: str | Path) -> Iterator[Dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_done_ids(path: str | Path) -> set[str]:
    """Ids already present in an output file, so a rerun can skip them."""
    done: set[str] = set()
    for record in read_jsonl(path):
        uid = record.get(ID_KEY)
        if uid is not None:
            done.add(str(uid))
    return done


class JsonlWriter:
    """Append-only writer that flushes to disk so a preempted job keeps its progress."""

    def __init__(self, path: str | Path, flush_every: int = 50) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.flush_every = flush_every
        self._handle = open(self.path, "a", encoding="utf-8")
        self._since_flush = 0

    def write(self, record: Dict[str, Any]) -> None:
        self._handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._since_flush += 1
        if self._since_flush >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._since_flush = 0

    def close(self) -> None:
        self.flush()
        self._handle.close()

    def __enter__(self) -> "JsonlWriter":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def write_jsonl_atomic(path: str | Path, records: Iterable[Dict[str, Any]]) -> int:
    """Whole-file write via a temp file, for layers that recompute everything."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return count


def pending_records(
    input_path: str | Path,
    output_path: str | Path,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Input records whose id is not yet in the output file."""
    done = load_done_ids(output_path)
    pending: List[Dict[str, Any]] = []
    for record in read_jsonl(input_path):
        uid = record.get(ID_KEY)
        if uid is None:
            raise ValueError(f"record without '{ID_KEY}': {str(record)[:200]}")
        if str(uid) in done:
            continue
        pending.append(record)
        if limit is not None and len(pending) >= limit:
            break
    return pending
