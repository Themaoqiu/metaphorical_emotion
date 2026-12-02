"""MET-Meme (HF mirror Anthony3456347095/MET-Meme) -> pipeline JSONL.

Writes images to data/metmeme/images/ (content-addressed) and one record per
row to data/metmeme/<split>.jsonl with the fields Layer 0+ expect.

The conversion is faithful: every row is kept, including the ~70 groups of
byte-identical images (38 of them span splits, 20 carry conflicting labels).
Deduplication is Layer 0's job, so the benchmark splits stay complete.

The source labels are 7-class with no neutral: 1 happiness, 2 love, 3 anger,
4 sorrow, 5 fear, 6 hate, 7 surprise.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import fire

SPLITS = ("train", "validation", "test")
_LABEL_RE = re.compile(r"^\s*\d+\s*\(\s*([a-zA-Z]+)\s*\)\s*$")

# Stray Chinese values found in the raw modality/category columns.
_MODALITY_FIX = {
    "image主导": "image dominant",
    "text主导": "text",
    "图像": "image",
    "image加text": "complementary",
    "image与text互补主导": "complementary",
}


def _label(raw: str) -> str:
    m = _LABEL_RE.match(raw or "")
    return m.group(1).lower() if m else ""


def _clean(value: str) -> str:
    value = (value or "").strip()
    return _MODALITY_FIX.get(value, value)


def convert(root: str = "data/metmeme", drop_list: str = "output/dedup/drop_train.jsonl") -> None:
    import pyarrow.parquet as pq

    root_path = Path(root)
    # Layer 0 drop list, keyed "<parquet file>#<row index>". Only the train split is
    # filtered; validation/test are the in-domain bench and must stay complete.
    dropped: set[str] = set()
    drop_path = Path(drop_list)
    if drop_path.exists():
        for row in map(json.loads, open(drop_path, encoding="utf-8")):
            if row["dataset"] == "metmeme":
                dropped.add(row["key"])
    image_dir = root_path / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        table = pq.read_table(root_path / f"{split}-00000-of-00001.parquet")
        rows = table.to_pylist()
        out_path = root_path / f"{split}.jsonl"

        labels: Counter = Counter()
        langs: Counter = Counter()
        n_drop = 0
        with open(out_path, "w", encoding="utf-8") as out:
            for index, row in enumerate(rows):
                name = row["images_name"] or f"row{index}"
                lang = "zh" if name.startswith("Chinese/") else "en" if name.startswith("English/") else "unk"
                image = row["image"] or {}
                payload = image.get("bytes")
                if not payload:
                    continue
                if split == "train" and f"{(root_path / f'{split}-00000-of-00001.parquet').name}#{index}" in dropped:
                    n_drop += 1
                    continue
                digest = hashlib.sha1(payload).hexdigest()
                # Row-based uid: unique even when two rows share identical image bytes.
                uid = f"metmeme-{split}-{index:05d}"

                suffix = Path(name).suffix.lower() or ".jpg"
                # Content-addressed file: identical images share one file on disk.
                image_path = image_dir / f"{digest[:16]}{suffix}"
                if not image_path.exists():
                    image_path.write_bytes(payload)

                label = _label(row["sentiment category"])
                is_metaphor = str(row["metaphor occurrence"]).strip() == "1"
                record = {
                    "uid": uid,
                    "source": "metmeme",
                    "split": split,
                    "lang": lang,
                    "orig_name": name,
                    "image_path": str(image_path.resolve()),
                    "image_sha1": digest,
                    "ocr_text": (row["text"] or "").strip(),
                    "gold_emotion": label,
                    "gold_emotion_taxonomy": "metmeme7",
                    "is_metaphor": is_metaphor,
                    "gold_target": (row["target domain"] or "").strip() if is_metaphor else "",
                    "gold_source": (row["source domain"] or "").strip() if is_metaphor else "",
                    "meta": {
                        "sentiment_degree": row["sentiment degree"],
                        "intention": row["intention detection"],
                        "offensiveness": row["offensiveness detection"],
                        "metaphor_category": _clean(row["metaphor category"]),
                        "target_modality": _clean(row["target modality"]),
                        "source_modality": _clean(row["source modality"]),
                    },
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                labels[label] += 1
                langs[lang] += 1
        print(f"[{split}] {sum(labels.values())} -> {out_path}" + (f" (dropped {n_drop} bench duplicates)" if n_drop else ""))
        print(f"   labels: {dict(labels.most_common())}")
        print(f"   langs:  {dict(langs)}")


if __name__ == "__main__":
    fire.Fire(convert)
