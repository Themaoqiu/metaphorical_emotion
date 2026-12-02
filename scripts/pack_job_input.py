"""Pack a reader input JSONL + its images into a self-contained job bundle.

The job container sees the S3 'data' channel at /opt/ml/input/data/data, so
image_path in the bundle is rewritten relative to that mount.

python scripts/pack_job_input.py <input.jsonl> <bundle_dir>
"""
import json
import shutil
import sys
from pathlib import Path

CHANNEL = "/opt/ml/input/data/data"
src, out = Path(sys.argv[1]), Path(sys.argv[2])
(out / "images").mkdir(parents=True, exist_ok=True)
n = 0
with open(out / "input.jsonl", "w", encoding="utf-8") as handle:
    for line in open(src, encoding="utf-8"):
        rec = json.loads(line)
        img = Path(rec["image_path"])
        dst = out / "images" / img.name
        if not dst.exists():
            shutil.copy2(img, dst)
        rec["image_path"] = f"{CHANNEL}/images/{img.name}"
        handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
        n += 1
print(f"{n} records, {len(list((out / 'images').iterdir()))} images -> {out}")
