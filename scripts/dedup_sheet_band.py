"""Sheet of verified pairs with pHash dist <= dmax and block_max in [lo, hi)."""
import json
import random
import sys

sys.path.insert(0, ".")
from PIL import Image, ImageDraw  # noqa: E402

from annotator.dedup.verify import ImageLoader  # noqa: E402

dmax, lo, hi, n, out = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
rows = [r for r in map(json.loads, open("output/dedup/verified.jsonl")) if r.get("pix")]
pool = [r for r in rows if r["dist"] <= dmax and lo <= r["pix"]["block_max"] < hi]
print(f"pool size: {len(pool)}")
chosen = random.Random(1).sample(pool, min(n, len(pool)))
loader = ImageLoader()
W = H = 200
sheet = Image.new("RGB", (2 * W + 150, H * max(1, len(chosen))), "white")
draw = ImageDraw.Draw(sheet)
for i, r in enumerate(chosen):
    for col, side in enumerate(("train", "bench")):
        img = loader.load(r[side]).convert("RGB")
        img.thumbnail((W - 6, H - 6))
        sheet.paste(img, (col * W + 3, i * H + 3))
    draw.text((2 * W + 6, i * H + 8), f"bmax={r['pix']['block_max']:.1f} d={r['dist']}", fill="black")
    draw.text((2 * W + 6, i * H + 28), f"{r['train']['dataset']}->{r['bench']['dataset']}", fill="blue")
sheet.save(out, quality=80)
print(out, len(chosen))
