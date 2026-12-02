"""Layer 4: draw a label set per sample, write an image-conditioned trace, and
retry up to max_trace_retries when the trace fails validation.

Input: Layer 3 certified rows. Output: one row per uid with prompt, options,
answer and trace (or the last rejection reason).

The hindsight check (base model must derive the answer from <caption> and
<metaphor> alone) runs as a separate GPU job on this output; see layer4_hindsight.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..backends import ChatRequest, build_backend
from ..config import PipelineConfig
from ..io_utils import ID_KEY, JsonlWriter, load_done_ids, read_jsonl
from ..prompts.trace import TRACE_SYSTEM_PROMPT, build_student_prompt, build_trace_prompt, validate_trace
from ..taxonomy import gold_in, sample_taxonomy


def _plan(record: Dict[str, Any], seed: int) -> Dict[str, Any]:
    """Deterministic per-uid label-set draw, so reruns ask the same question."""
    rng = random.Random(f"{seed}:{record[ID_KEY]}")
    taxonomy, options = sample_taxonomy(rng, record["hub_label"])
    answer = gold_in(options, record["hub_dist"], taxonomy)
    return {"taxonomy": taxonomy, "options": list(options), "answer": answer}


def run(
    input_path: str | Path,
    output_path: str | Path,
    config: Optional[PipelineConfig] = None,
    limit: Optional[int] = None,
    seed: int = 0,
) -> Dict[str, int]:
    config = config or PipelineConfig()
    output_path = Path(output_path)
    done = load_done_ids(output_path)

    pending: Dict[str, Dict[str, Any]] = {}
    for record in read_jsonl(input_path):
        uid = str(record[ID_KEY])
        if uid in done or not record.get("image_path") or not Path(record["image_path"]).exists():
            continue
        pending[uid] = {"record": record, **_plan(record, seed)}
        if limit is not None and len(pending) >= limit:
            break

    stats = {"requested": len(pending), "ok": 0, "rejected": 0}
    if not pending:
        return stats

    backend = build_backend(config.trace_writer)
    attempts = {uid: 0 for uid in pending}
    last_reason: Dict[str, str] = {}

    with JsonlWriter(output_path) as writer:
        todo = list(pending)
        while todo:
            requests: List[ChatRequest] = []
            for uid in todo:
                item = pending[uid]
                requests.append(
                    ChatRequest(
                        uid=uid,
                        prompt=build_trace_prompt(item["record"], item["options"], item["answer"]),
                        image_path=item["record"]["image_path"],
                        system_prompt=TRACE_SYSTEM_PROMPT,
                    )
                )
            retry: List[str] = []
            for result in backend.generate(requests):
                uid = result["uid"]
                item = pending[uid]
                attempts[uid] += 1
                trace = (result.get("response") or "").strip()
                reason = validate_trace(trace, item["answer"], item["record"])
                if reason is None:
                    writer.write(_row(item, uid, trace, attempts[uid], ok=True))
                    stats["ok"] += 1
                elif attempts[uid] < config.max_trace_retries:
                    last_reason[uid] = reason
                    retry.append(uid)
                else:
                    writer.write(_row(item, uid, trace, attempts[uid], ok=False, reason=reason))
                    stats["rejected"] += 1
            todo = retry
    return stats


def _row(item: Dict[str, Any], uid: str, trace: str, attempts: int, ok: bool, reason: str = "") -> Dict[str, Any]:
    record = item["record"]
    row = {
        ID_KEY: uid,
        "source": record.get("source"),
        "image_path": record["image_path"],
        "taxonomy": item["taxonomy"],
        "options": item["options"],
        "prompt": build_student_prompt(item["options"]),
        "answer": item["answer"],
        "hub_label": record["hub_label"],
        "pathway": record.get("pathway"),
        "is_metaphor": record.get("is_metaphor"),
        "trace": trace,
        "ok": ok,
        "attempts": attempts,
    }
    if reason:
        row["reject_reason"] = reason
    return row
