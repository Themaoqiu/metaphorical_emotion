"""Layer 5: balance the annotated pool and split it into SFT and RL sets.

Two constraints that matter for the result rather than for tidiness:

1. Near-duplicate training images (Layer 0's train_groups.jsonl) must stay on
   ONE side of the SFT/RL boundary. Otherwise part of the RL gain is just SFT
   having already seen the image, and the ablation misreads.
2. neutral and literal (non-metaphor) samples are deliberately up-weighted
   toward the benchmarks' own proportions. v1 trained on ~3% neutral and then
   scored below chance on II-Bench, whose neutral share is 57%.

Balancing is proportional sampling, not duplication: we only ever drop.
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..io_utils import ID_KEY, read_jsonl, write_jsonl_atomic


def _group_index(groups_path: str | Path) -> Dict[str, int]:
    """image key -> dedup group id, for images that share a group."""
    index: Dict[str, int] = {}
    path = Path(groups_path)
    if not path.exists():
        return index
    for row in read_jsonl(path):
        if row.get("size", 1) > 1:
            index[Path(row["key"]).name.split("#")[0]] = row["group"]
    return index


def _key_of(record: Dict[str, Any]) -> str:
    return Path(record.get("image_path", "")).name


def balance(
    records: List[Dict[str, Any]],
    neutral_target: float = 0.25,
    literal_target: float = 0.35,
    seed: int = 0,
) -> List[Dict[str, Any]]:
    """Downsample over-represented cells so neutral and literal reach their
    target shares. Returns a subset; never duplicates."""
    rng = random.Random(seed)
    neutral = [r for r in records if r.get("hub_label") == "neutral"]
    rest = [r for r in records if r.get("hub_label") != "neutral"]
    # Keep all neutral; cap the rest so neutral reaches its share.
    if neutral and neutral_target > 0:
        cap = int(len(neutral) * (1 - neutral_target) / neutral_target)
        if len(rest) > cap:
            rng.shuffle(rest)
            rest = rest[:cap]
    pool = neutral + rest

    literal = [r for r in pool if not r.get("is_metaphor")]
    metaphor = [r for r in pool if r.get("is_metaphor")]
    if literal and literal_target > 0:
        cap = int(len(literal) * (1 - literal_target) / literal_target)
        if len(metaphor) > cap:
            rng.shuffle(metaphor)
            metaphor = metaphor[:cap]
    out = literal + metaphor
    rng.shuffle(out)
    return out


def split(
    records: List[Dict[str, Any]],
    groups: Dict[str, int],
    sft_n: int,
    rl_n: int,
    seed: int = 0,
) -> Dict[str, List[Dict[str, Any]]]:
    """Group-aware split: every dedup group lands wholly in sft or rl."""
    rng = random.Random(seed)
    by_group: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        gid = groups.get(_key_of(r))
        by_group[("g", gid) if gid is not None else ("u", r[ID_KEY])].append(r)
    blocks = list(by_group.values())
    rng.shuffle(blocks)

    sft: List[Dict[str, Any]] = []
    rl: List[Dict[str, Any]] = []
    for block in blocks:
        if len(sft) < sft_n:
            sft.extend(block)
        elif len(rl) < rl_n:
            rl.extend(block)
        else:
            break
    return {"sft": sft[:sft_n], "rl": rl[:rl_n]}


def run(
    input_path: str | Path,
    out_dir: str | Path = "output/splits",
    groups_path: str | Path = "output/dedup/train_groups.jsonl",
    sft_n: int = 10000,
    rl_n: int = 10000,
    neutral_target: float = 0.25,
    literal_target: float = 0.35,
    seed: int = 0,
) -> Dict[str, Any]:
    records = list(read_jsonl(input_path))
    groups = _group_index(groups_path)
    kept = balance(records, neutral_target, literal_target, seed)
    parts = split(kept, groups, sft_n, rl_n, seed)

    out = Path(out_dir)
    stats: Dict[str, Any] = {"input": len(records), "after_balance": len(kept)}
    for name, rows in parts.items():
        write_jsonl_atomic(out / f"{name}.jsonl", rows)
        stats[name] = {
            "n": len(rows),
            "neutral": round(sum(r.get("hub_label") == "neutral" for r in rows) / max(1, len(rows)), 3),
            "literal": round(sum(not r.get("is_metaphor") for r in rows) / max(1, len(rows)), 3),
            "labels": dict(Counter(r.get("hub_label") for r in rows).most_common(5)),
            "sources": dict(Counter(r.get("source") for r in rows).most_common()),
            "pathways": dict(Counter(r.get("pathway") for r in rows).most_common()),
        }
    # A group spanning both splits would silently inflate the RL ablation.
    gids = {g: s for s, rows in parts.items() for r in rows
            if (g := groups.get(_key_of(r))) is not None}
    overlap = sum(1 for r in parts["rl"] if (g := groups.get(_key_of(r))) is not None and gids.get(g) == "sft")
    stats["group_leak_sft_to_rl"] = overlap
    assert overlap == 0, f"{overlap} RL rows share a dedup group with SFT"
    return stats
