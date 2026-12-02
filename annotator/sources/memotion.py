"""Memotion (SemEval-2020 Task 8, MMSoc re-split copy) -> pipeline JSONL.

Columns: image {bytes,path}, text_ocr, text_corrected, humor, sarcasm,
offensive, motivational, sentiment (5-level), split.

Memotion labels sentiment, not emotion categories, so gold_emotion is left
unset and gold_sentiment carries the 5-level value mapped onto our valence5
taxonomy. Readers supply the hub distribution; the human sentiment is the
check on them.

Heavy overlap with MET-Meme EN: Layer 0 found ~1,300 Memotion images also in the
MET-Meme val/test bench. Those are dropped here.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import fire

# Memotion's 5 sentiment levels -> our valence5 taxonomy wording.
SENTIMENT = {
    "very_positive": "very positive",
    "positive": "positive",
    "neutral": "neutral",
    "negative": "negative",
    "very_negative": "very negative",
}


def convert(root: str = "data/memotion", drop_list: str = "output/dedup/drop_train.jsonl") -> None:
    import pyarrow.parquet as pq

    base = Path(root)
    image_dir = base / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    dropped = set()
    drop_path = Path(drop_list)
    if drop_path.exists():
        for row in map(json.loads, open(drop_path, encoding="utf-8")):
            if row["dataset"] == "memotion":
                dropped.add(row["key"])  # "<parquet file>#<row index>"

    labels: Counter = Counter()
    n_drop = n_skip = 0
    out_path = base / "train.jsonl"
    with open(out_path, "w", encoding="utf-8") as out:
        for parquet in sorted((base / "raw/data").glob("*.parquet")):
            table = pq.read_table(parquet)
            cols = {c: table.column(c).to_pylist() for c in table.column_names}
            for i in range(table.num_rows):
                if f"{parquet.name}#{i}" in dropped:
                    n_drop += 1
                    continue
                payload = (cols["image"][i] or {}).get("bytes")
                if not payload:
                    n_skip += 1
                    continue
                sentiment = SENTIMENT.get((cols["sentiment"][i] or "").strip())
                if not sentiment:
                    n_skip += 1
                    continue
                digest = hashlib.sha1(payload).hexdigest()
                img = image_dir / f"{digest[:16]}.jpg"
                if not img.exists():
                    img.write_bytes(payload)
                text = (cols.get("text_corrected", cols["text_ocr"])[i] or cols["text_ocr"][i] or "").strip()
                out.write(json.dumps({
                    "uid": f"memotion-{digest[:12]}",
                    "source": "memotion",
                    "split": "train",
                    "lang": "en",
                    "orig_name": (cols["image"][i] or {}).get("path"),
                    "image_path": str(img.resolve()),
                    "image_sha1": digest,
                    "ocr_text": text,
                    "gold_sentiment": sentiment,
                    "gold_sentiment_taxonomy": "valence5",
                    "meta": {k: cols[k][i] for k in ("humor", "sarcasm", "offensive", "motivational") if k in cols},
                }, ensure_ascii=False) + "\n")
                labels[sentiment] += 1
    print(f"-> {out_path}: {sum(labels.values())} rows "
          f"(dropped {n_drop} as bench duplicates, skipped {n_skip})")
    print("sentiment:", dict(labels.most_common()))


if __name__ == "__main__":
    fire.Fire(convert)
