"""Run a model over a bench.jsonl and score it in that benchmark's own taxonomy.

Each benchmark prompts with its native option list (3-class polarity, Mikels-8,
MET-Meme-7, ...), so one model is compared across taxonomies without ever being
asked to answer in a label set the benchmark does not use.

Scoring: accuracy, macro-F1, per-class recall, polarity accuracy (every taxonomy
folded to pos/neu/neg through the VAD projection), and parse-failure rate -
the last one matters because a baseline that ignores the format silently scores
as "wrong" rather than "unparseable".
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from .backends import ChatRequest, build_backend
from .config import PipelineConfig, ReaderConfig
from .io_utils import ID_KEY, JsonlWriter, load_done_ids, read_jsonl
from .prompts.trace import build_student_prompt
from .taxonomy import POLARITY_BAND, normalize_label, vad

ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)


def parse_answer(text: str, options: List[str]) -> Optional[str]:
    """Prefer the tagged answer; fall back to a bare option mention so that
    untrained baselines are scored on content, not on format compliance."""
    if not text:
        return None
    match = ANSWER_RE.search(text)
    candidate = normalize_label(match.group(1)) if match else ""
    lowered = {normalize_label(o): o for o in options}
    if candidate in lowered:
        return lowered[candidate]
    for norm, original in lowered.items():     # tagged but verbose
        if candidate and norm in candidate:
            return original
    tail = normalize_label(text)[-400:]        # untagged: last option mentioned
    hits = [(tail.rfind(n), o) for n, o in lowered.items() if n in tail]
    return max(hits)[1] if hits else None


def polarity(label: str) -> str:
    try:
        v = vad(label)[0]
    except KeyError:
        return "unknown"
    return "positive" if v > POLARITY_BAND else "negative" if v < -POLARITY_BAND else "neutral"


def score(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    scored = [r for r in rows if r.get("pred")]
    n, parsed = len(rows), len(scored)
    hit = sum(r["pred"] == r["gold"] for r in scored)
    pol = sum(polarity(r["pred"]) == polarity(r["gold"]) for r in scored)

    tp, fp, fn = Counter(), Counter(), Counter()
    support = Counter(r["gold"] for r in rows)
    for r in scored:
        if r["pred"] == r["gold"]:
            tp[r["gold"]] += 1
        else:
            fp[r["pred"]] += 1
            fn[r["gold"]] += 1
    f1s, recalls = {}, {}
    for label in support:
        p = tp[label] / (tp[label] + fp[label]) if tp[label] + fp[label] else 0.0
        rec = tp[label] / (tp[label] + fn[label]) if tp[label] + fn[label] else 0.0
        f1s[label] = 2 * p * rec / (p + rec) if p + rec else 0.0
        recalls[label] = rec
    return {
        "n": n, "parsed": parsed, "parse_fail": round(1 - parsed / n, 4) if n else 0.0,
        # Unparsed answers count as wrong, so accuracy is over all rows.
        "acc": round(hit / n, 4) if n else 0.0,
        "macro_f1": round(sum(f1s.values()) / len(f1s), 4) if f1s else 0.0,
        "polarity_acc": round(pol / n, 4) if n else 0.0,
        "per_class_recall": {k: round(v, 3) for k, v in sorted(recalls.items())},
        "support": dict(support.most_common()),
    }


def run(
    bench_path: str | Path,
    out_path: str | Path,
    reader: ReaderConfig,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    bench = {str(r[ID_KEY]): r for r in read_jsonl(bench_path)}
    done = load_done_ids(out_path)
    todo = [r for uid, r in bench.items() if uid not in done and Path(r["image_path"]).exists()]
    if limit:
        todo = todo[:limit]

    if todo:
        backend = build_backend(reader)
        requests = [
            ChatRequest(uid=str(r[ID_KEY]), prompt=_prompt(r), image_path=r["image_path"],
                        system_prompt=SYSTEM_PROMPT)
            for r in todo
        ]
        with JsonlWriter(out_path) as writer:
            for result in backend.generate(requests):
                uid = result["uid"]
                raw = result.get("response") or ""
                writer.write({ID_KEY: uid, "bench": bench[uid]["bench"],
                              "gold": bench[uid]["gold_label"],
                              "pred": parse_answer(raw, bench[uid]["options"]),
                              "raw": raw[-600:]})

    rows = [r for r in read_jsonl(out_path) if str(r[ID_KEY]) in bench]
    if limit:
        rows = rows[:limit]
    return score(rows)


SYSTEM_PROMPT = (
    "You are a careful annotator of the emotion conveyed by an image. "
    "Answer with exactly one label from the list you are given."
)


def _prompt(record: Dict[str, Any]) -> str:
    text = record.get("ocr_text") or ""
    prefix = f'Text in the image: "{text}"\n' if text.strip() else ""
    return prefix + build_student_prompt(record["options"])


def report(paths: List[str]) -> None:
    """Print one row per (bench, result file)."""
    print("%-18s %6s %7s %9s %9s %8s" % ("bench", "n", "acc", "macro_f1", "polarity", "unparsed"))
    for path in paths:
        rows = list(read_jsonl(path))
        if not rows:
            continue
        s = score(rows)
        print("%-18s %6d %7.3f %9.3f %9.3f %8.3f"
              % (rows[0].get("bench", Path(path).stem), s["n"], s["acc"],
                 s["macro_f1"], s["polarity_acc"], s["parse_fail"]))
