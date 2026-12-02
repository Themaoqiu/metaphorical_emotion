"""Render calibration pairs side by side (train | bench), one row per pair, grouped by distance."""
import io
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image, ImageDraw

DATA = Path("data")
pairs = [json.loads(l) for l in open("output/dedup/calibration_pairs.jsonl", encoding="utf-8")]
want = [int(x) for x in sys.argv[1].split(",")]
per = int(sys.argv[2]) if len(sys.argv) > 2 else 4
out = sys.argv[3] if len(sys.argv) > 3 else "output/dedup/sheet.jpg"

_pq_cache = {}


def load(row):
    ds, key = row["dataset"], row["key"]
    base = DATA / ds
    if "#" in key:
        fname, idx = key.rsplit("#", 1)
        hits = list(base.rglob(fname))
        path = hits[0]
        if path not in _pq_cache:
            _pq_cache[path] = pq.read_table(path, columns=["image"]).column(0).to_pylist()
        return Image.open(io.BytesIO(_pq_cache[path][int(idx)]["bytes"])).convert("RGB")
    return Image.open(base / key).convert("RGB")


chosen = [p for d in want for p in [q for q in pairs if q["dist"] == d][:per]]
W, H = 220, 220
sheet = Image.new("RGB", (2 * W + 140, H * len(chosen)), "white")
draw = ImageDraw.Draw(sheet)
for i, p in enumerate(chosen):
    for col, side in enumerate(("train", "bench")):
        try:
            img = load(p[side])
            img.thumbnail((W - 6, H - 6))
            sheet.paste(img, (col * W + 3, i * H + 3))
        except Exception as exc:
            draw.text((col * W + 5, i * H + 100), f"ERR {exc}"[:30], fill="red")
    draw.text((2 * W + 6, i * H + 8), f"d={p['dist']}", fill="black")
    draw.text((2 * W + 6, i * H + 30), f"{p['train']['dataset']}", fill="blue")
    draw.text((2 * W + 6, i * H + 50), f"-> {p['bench']['dataset']}", fill="blue")
sheet.save(out, quality=80)
print(out, len(chosen), "pairs")
