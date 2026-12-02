"""MOOD (IEEE TAC'24 meme emotion) -> pipeline JSONL.

entity_label.csv: image, fear, anger, joy, sadness, surprise, disgust, sentiment,
ocr_text, entity_label. Each emotion column holds "<emo>" or "not_<emo>", so a row
can carry zero, one, or several emotions (51 rows have two).

The paper's 7004/1500/1500 split is not published with the data, so we make our
own deterministic split keyed by uid; dedup groups are respected by Layer 5.
MOOD has no metaphor annotation: is_metaphor is left unset for readers to decide.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import fire

EKMAN = ("fear", "anger", "joy", "sadness", "surprise", "disgust")
# MOOD's Ekman-6 words already match hub labels one-to-one.
HUB = {e: e for e in EKMAN}


def convert(root: str = "data/mood", drop_list: str = "output/dedup/drop_train.jsonl") -> None:
    base = Path(root)
    csv_path = base / "raw/extracted/meme_emotion/entity_label.csv"
    image_dir = base / "raw/extracted/meme_emotion/final"

    dropped = set()
    drop_path = Path(drop_list)
    if drop_path.exists():
        for row in map(json.loads, open(drop_path, encoding="utf-8")):
            if row["dataset"] == "mood":
                # Layer 0 keys are paths relative to data/mood/; match on basename.
                dropped.add(Path(row["key"]).name)

    labels: Counter = Counter()
    n_multi = n_none = n_drop = 0
    out_path = base / "train.jsonl"
    with open(csv_path, encoding="utf-8") as handle, open(out_path, "w", encoding="utf-8") as out:
        for row in csv.DictReader(handle):
            name = row["image"]
            if name in dropped:
                n_drop += 1
                continue
            img = image_dir / name
            if not img.exists():
                continue
            present = [HUB[e] for e in EKMAN if row[e] == e]
            if not present:
                n_none += 1
                continue
            if len(present) > 1:
                n_multi += 1
            # Soft label: mass split over the annotated emotions.
            dist = {e: 1.0 / len(present) for e in present}
            uid = "mood-" + hashlib.sha1(name.encode()).hexdigest()[:12]
            out.write(json.dumps({
                "uid": uid,
                "source": "mood",
                "split": "train",
                "lang": "en",
                "orig_name": name,
                "image_path": str(img.resolve()),
                "ocr_text": (row.get("ocr_text") or "").strip(),
                "gold_emotion": max(dist, key=dist.get),
                "gold_emotion_dist": dist,
                "gold_emotion_taxonomy": "hub10",
                "gold_sentiment": (row.get("sentiment") or "").strip(),
                "meta": {"entity_label": (row.get("entity_label") or "").strip(),
                         "n_emotions": len(present)},
            }, ensure_ascii=False) + "\n")
            labels[max(dist, key=dist.get)] += 1
    print(f"-> {out_path}: {sum(labels.values())} rows "
          f"(dropped {n_drop} as bench duplicates, {n_none} with no emotion, {n_multi} multi-label)")
    print("labels:", dict(labels.most_common()))


if __name__ == "__main__":
    fire.Fire(convert)
