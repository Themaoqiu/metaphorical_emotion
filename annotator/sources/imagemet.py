"""ImageMet (visual metaphors with human source/target annotation) -> pipeline JSONL.

The HF copy AndreaJaunarena/ImageMet carries exactly the fields MetaThinker v1
conditioned on (source, target, generated_linguistic_metaphor, entailing_literal,
literal_description, objects, properties, relations), so it is that dataset.

No emotion label: gold_emotion is left unset and the readers supply it. The value
here is the human metaphor structure, which supervises <metaphor> and gives the
gold target/source pair for the RL process score.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import fire


def convert(root: str = "data/imagemet", drop_list: str = "output/dedup/drop_train.jsonl") -> None:
    import pyarrow.parquet as pq

    base = Path(root)
    parquet = base / "raw/hf_AndreaJaunarena_ImageMet/data/train-00000-of-00001.parquet"
    image_dir = base / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    dropped = set()
    drop_path = Path(drop_list)
    if drop_path.exists():
        for row in map(json.loads, open(drop_path, encoding="utf-8")):
            if row["dataset"] == "imagemet":
                dropped.add(row["key"])

    table = pq.read_table(parquet)
    cols = {c: table.column(c).to_pylist() for c in table.column_names}
    n_drop = n_skip = 0
    out_path = base / "train.jsonl"
    with open(out_path, "w", encoding="utf-8") as out:
        for i in range(table.num_rows):
            if f"{parquet.name}#{i}" in dropped:
                n_drop += 1
                continue
            payload = (cols["image_path"][i] or {}).get("bytes")
            if not payload:
                n_skip += 1
                continue
            digest = hashlib.sha1(payload).hexdigest()
            img = image_dir / f"{digest[:16]}.png"
            if not img.exists():
                img.write_bytes(payload)
            out.write(json.dumps({
                "uid": f"imagemet-{digest[:12]}",
                "source": "imagemet",
                "split": "train",
                "lang": "en",
                "image_path": str(img.resolve()),
                "image_sha1": digest,
                "ocr_text": "",
                # Every ImageMet item is metaphorical by construction.
                "is_metaphor": True,
                "gold_target": (cols["target"][i] or "").strip(),
                "gold_source": (cols["source"][i] or "").strip(),
                "meta": {k: (cols[k][i] or "") for k in
                         ("generated_linguistic_metaphor", "entailing_literal",
                          "literal_description", "objects", "properties", "relations",
                          "visual_elaboration")},
            }, ensure_ascii=False) + "\n")
    kept = table.num_rows - n_drop - n_skip
    print(f"-> {out_path}: {kept} rows (dropped {n_drop} as bench duplicates, skipped {n_skip})")
    print(f"   all rows metaphorical; human target/source present: "
          f"{sum(1 for i in range(table.num_rows) if cols['target'][i] and cols['source'][i])}")


if __name__ == "__main__":
    fire.Fire(convert)
