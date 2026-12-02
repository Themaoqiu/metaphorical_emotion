"""Layer 3: aggregate reader votes, then certify the GSH pathway.

Reads the Layer 1 records plus every Layer 2 reader file; writes one row per uid
with the soft hub label, the certified pathway, D, C, and the literal trap.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from ..aggregate import average_votes, dawid_skene
from ..config import PipelineConfig
from ..io_utils import ID_KEY, read_jsonl, write_jsonl_atomic
from ..pathway import certify
from ..taxonomy import HUB_LABELS, argmax_label, entropy, normalize_label


def _coerce_hub_label(text: str) -> Optional[str]:
    label = normalize_label(text)
    if label in HUB_LABELS:
        return label
    aliases = {
        "happiness": "joy",
        "happy": "joy",
        "sorrow": "sadness",
        "sad": "sadness",
        "hate": "disgust",
        "angry": "anger",
        "fearful": "fear",
        "surprised": "surprise",
        "loving": "love",
        "none": "neutral",
    }
    return aliases.get(label)


def run(
    base_path: str | Path,
    reader_paths: Iterable[str | Path],
    output_path: str | Path,
    config: Optional[PipelineConfig] = None,
    aggregator: str = "dawid_skene",
) -> Dict[str, int]:
    config = config or PipelineConfig()
    base = {str(r[ID_KEY]): r for r in read_jsonl(base_path)}

    per_item: Dict[str, Dict[str, Dict[str, float]]] = defaultdict(dict)
    parsed_by_uid: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for path in reader_paths:
        for row in read_jsonl(path):
            if not row.get("ok"):
                continue
            uid, reader = str(row[ID_KEY]), str(row["reader"])
            parsed = row.get("parsed") or {}
            parsed_by_uid[uid][reader] = parsed
            dist = parsed.get("emotion_distribution")
            if isinstance(dist, dict) and dist:
                per_item[uid][reader] = dist

    # Only items WITHOUT a human emotion label need aggregation.
    needs_vote = {uid for uid in per_item if not base.get(uid, {}).get("gold_emotion")}
    votes = {uid: per_item[uid] for uid in needs_vote}
    if aggregator == "dawid_skene":
        posteriors = dawid_skene(votes)
    elif aggregator == "average":
        posteriors = {uid: average_votes(list(readers.values())) for uid, readers in votes.items()}
    else:
        raise ValueError(f"unknown aggregator '{aggregator}'")

    stats = {"total": 0, "dropped_ambiguous": 0, "no_readers": 0}
    rows: List[Dict[str, Any]] = []

    for uid, record in base.items():
        readers = parsed_by_uid.get(uid, {})
        if not readers:
            stats["no_readers"] += 1
            continue
        stats["total"] += 1

        gold = record.get("gold_emotion")
        if gold:
            hub_label = _coerce_hub_label(str(gold)) or "neutral"
            hub_dist = {label: (1.0 if label == hub_label else 0.0) for label in HUB_LABELS}
            label_source = "human"
            label_entropy = 0.0
        else:
            hub_dist = posteriors.get(uid) or {}
            if not hub_dist:
                stats["no_readers"] += 1
                continue
            hub_label = argmax_label(hub_dist)
            label_source = aggregator
            label_entropy = entropy(hub_dist)
            if label_entropy > config.max_label_entropy:
                stats["dropped_ambiguous"] += 1
                continue

        # Majority vote over the readers' literal-side answers.
        literal_votes = [
            _coerce_hub_label(str(p.get("literal_emotion", ""))) for p in readers.values()
        ]
        literal_votes = [v for v in literal_votes if v]
        literal_emotion = max(set(literal_votes), key=literal_votes.count) if literal_votes else None

        stands_alone_votes = [
            bool(p.get("literal_scene_stands_alone")) for p in readers.values()
        ]
        stands_alone = (
            sum(stands_alone_votes) > len(stands_alone_votes) / 2 if stands_alone_votes else None
        )

        if record.get("is_metaphor") is not None:
            is_metaphor = bool(record["is_metaphor"])
        else:
            flags = [bool(p.get("is_metaphor")) for p in readers.values()]
            is_metaphor = sum(flags) > len(flags) / 2 if flags else False

        mappings = [
            {
                "target_domain": str(p.get("target_domain", "")),
                "source_domain": str(p.get("source_domain", "")),
            }
            for p in readers.values()
        ]
        gold_mapping = None
        if record.get("gold_target") or record.get("gold_source"):
            gold_mapping = {
                "target_domain": str(record.get("gold_target", "")),
                "source_domain": str(record.get("gold_source", "")),
            }

        result = certify(
            literal_emotion=literal_emotion,
            conveyed_emotion=hub_label,
            is_metaphor=is_metaphor,
            mappings=mappings,
            scene_stands_alone=stands_alone,
            gold_mapping=gold_mapping,
        )

        captions = [str(p.get("literal_caption", "")) for p in readers.values() if p.get("literal_caption")]
        rows.append(
            {
                ID_KEY: uid,
                "source": record.get("source"),
                "image_path": record.get("image_path"),
                "ocr_text": record.get("ocr_text"),
                "caption": max(captions, key=len) if captions else "",
                "hub_label": hub_label,
                "hub_dist": hub_dist,
                "label_source": label_source,
                "label_entropy": round(label_entropy, 4),
                "is_metaphor": is_metaphor,
                "target_domain": gold_mapping["target_domain"] if gold_mapping else mappings[0]["target_domain"],
                "source_domain": gold_mapping["source_domain"] if gold_mapping else mappings[0]["source_domain"],
                "mapping_source": "human" if gold_mapping else "reader",
                "pathway": result.pathway,
                "deviation_D": result.deviation,
                "conventionality_C": result.conventionality,
                "literal_trap": result.literal_trap,
                "pathway_reason": result.reason,
                "n_readers": len(readers),
            }
        )

    write_jsonl_atomic(output_path, rows)
    stats["written"] = len(rows)
    return stats
