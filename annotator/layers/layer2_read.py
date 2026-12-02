"""Layer 2: one merged call per reader per sample.

Input record (from Layer 0/1):
    {"uid", "image_path", "ocr_text"?, "source", "gold_emotion"?, "gold_target"?, "gold_source"?, "is_metaphor"?}
Output record (one per uid per reader):
    {"uid", "reader", "ok", "parsed"|"error", "raw"}
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from ..backends import ChatRequest, build_backend
from ..config import PipelineConfig, ReaderConfig
from ..io_utils import ID_KEY, JsonlWriter, read_jsonl
from ..prompts.reader import READER_SYSTEM_PROMPT, build_reader_prompt, parse_reader_response


def _done_pairs(path: Path) -> set[tuple[str, str]]:
    return {(str(r.get(ID_KEY)), str(r.get("reader"))) for r in read_jsonl(path)}


def run(
    input_path: str | Path,
    output_path: str | Path,
    reader: ReaderConfig,
    config: Optional[PipelineConfig] = None,
    limit: Optional[int] = None,
) -> Dict[str, int]:
    config = config or PipelineConfig()
    output_path = Path(output_path)
    done = _done_pairs(output_path)

    requests: List[ChatRequest] = []
    for record in read_jsonl(input_path):
        uid = str(record[ID_KEY])
        if (uid, reader.name) in done:
            continue
        image_path = record.get("image_path")
        if not image_path or not Path(image_path).exists():
            continue
        # Readers are blind to every gold field. In particular the human
        # target/source mapping must NOT be shown: Layer 3 scores conventionality C
        # by comparing the reader's mapping against it, so leaking it would push C
        # to ~1 and label nearly every metaphor 'direct'.
        requests.append(
            ChatRequest(
                uid=uid,
                prompt=build_reader_prompt(record.get("ocr_text")),
                image_path=image_path,
                system_prompt=READER_SYSTEM_PROMPT,
            )
        )
        if limit is not None and len(requests) >= limit:
            break

    stats = {"requested": len(requests), "ok": 0, "failed": 0}
    if not requests:
        return stats

    backend = build_backend(reader)
    with JsonlWriter(output_path) as writer:
        for result in backend.generate(requests):
            uid = result.get("uid")
            raw = result.get("response")
            record: Dict[str, Any] = {ID_KEY: uid, "reader": reader.name, "raw": raw}
            try:
                record["parsed"] = parse_reader_response(raw or "")
                record["ok"] = True
                stats["ok"] += 1
            except Exception as exc:  # keep the row so a rerun can see what failed
                record["ok"] = False
                record["error"] = f"{type(exc).__name__}: {exc}"
                stats["failed"] += 1
            writer.write(record)
    return stats
