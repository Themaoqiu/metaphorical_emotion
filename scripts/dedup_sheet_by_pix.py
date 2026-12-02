"""Contact sheet of verified pairs sampled from block_max bands: python ... 10-15,15-20,20-30 3 out.jpg"""
import json
import random
import sys

sys.path.insert(0, ".")
from PIL import Image, ImageDraw  # noqa: E402

from annotator.dedup.verify import ImageLoader  # noqa: E402

bands = [tuple(float(x) for x in b.split("-")) for b in sys.argv[1].split(",")]
per, out = int(sys.argv[2]), sys.argv[3]
rows = [r for r in map(json.loads, open("output/dedup/verified.jsonl")) if r.get("pix")]
rng = random.Random(0)
chosen = []
for lo, hi in bands:
    pool = [r for r in rows if lo <= r["pix"]["block_max"] < hi]
    chosen += rng.sample(pool, min(per, len(pool)))
loader = ImageLoader()
W = H = 200
sheet = Image.new("RGB", (2 * W + 150, H * len(chosen)), "white")
draw = ImageDraw.Draw(sheet)
for i, r in enumerate(chosen):
    for col, side in enumerate(("train", "bench")):
        img = loader.load(r[side]).convert("RGB")
        img.thumbnail((W - 6, H - 6))
        sheet.paste(img, (col * W + 3, i * H + 3))
    draw.text((2 * W + 6, i * H + 8), f"bmax={r['pix']['block_max']:.1f}", fill="black")
    draw.text((2 * W + 6, i * H + 28), f"d={r['dist']}", fill="black")
    draw.text((2 * W + 6, i * H + 48), f"{r['train']['dataset']}->", fill="blue")
    draw.text((2 * W + 6, i * H + 66), f"{r['bench']['dataset']}", fill="blue")
sheet.save(out, quality=80)
print(out, len(chosen))
