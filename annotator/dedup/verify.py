"""Layer 0 step 3: pixel-level verification of pHash candidates.

pHash cannot tell a true duplicate from a meme TEMPLATE reused with different
text: text is a small part of the frame, so the low-frequency hash barely moves
(observed: identical pHash for the same template with different captions).

A true duplicate differs only by re-encoding/resizing, so differences are small
everywhere. A template with new text differs strongly in the text regions. So we
compare on a grid and look at the WORST block, not the mean.

  block_max = max over 16x16 blocks of mean |a - b| (grayscale 256x256, 0..255)
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Dict, List

import fire

DATA = Path("data")


class ImageLoader:
    def __init__(self, data_root: Path = DATA) -> None:
        self.root = data_root
        self._pq: Dict[Path, list] = {}

    def load(self, row: dict):
        from PIL import Image, ImageOps

        base = self.root / row["dataset"]
        key = row["key"]
        if "#" in key:
            fname, idx = key.rsplit("#", 1)
            path = next(base.rglob(fname))
            if path not in self._pq:
                import pyarrow.parquet as pq

                self._pq[path] = pq.read_table(path, columns=["image"]).column(0).to_pylist()
            payload = self._pq[path][int(idx)]["bytes"]
            img = Image.open(io.BytesIO(payload))
        else:
            img = Image.open(base / key)
        img.seek(0)
        return ImageOps.exif_transpose(img).convert("L")


def block_diff(a, b, size: int = 256, grid: int = 16) -> Dict[str, float]:
    import numpy as np

    x = np.asarray(a.resize((size, size)), dtype=np.float32)
    y = np.asarray(b.resize((size, size)), dtype=np.float32)
    d = np.abs(x - y)
    step = size // grid
    blocks = d.reshape(grid, step, grid, step).mean(axis=(1, 3))
    return {"mean": float(d.mean()), "block_max": float(blocks.max()), "block_p95": float(np.percentile(blocks, 95))}


def run(pairs_path: str = "output/dedup/candidates.jsonl", out_path: str = "output/dedup/verified.jsonl") -> None:
    loader = ImageLoader()
    pairs = [json.loads(l) for l in open(pairs_path, encoding="utf-8")]
    n = 0
    with open(out_path, "w", encoding="utf-8") as handle:
        for item in pairs:
            try:
                item["pix"] = block_diff(loader.load(item["train"]), loader.load(item["bench"]))
            except Exception as exc:
                item["pix"] = None
                item["pix_error"] = f"{type(exc).__name__}: {exc}"[:200]
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
            n += 1
    print(f"verified {n} pairs -> {out_path}")


def histogram(path: str = "output/dedup/verified.jsonl") -> None:
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    ok = [r for r in rows if r.get("pix")]
    print(f"pairs: {len(rows)}  with pixel score: {len(ok)}")
    edges = [0, 2, 4, 6, 8, 10, 15, 20, 30, 50, 80, 256]
    print("block_max histogram (rows = pHash distance):")
    header = "d    " + " ".join(f"{lo:>3}-{hi:<3}" for lo, hi in zip(edges, edges[1:]))
    print(header)
    for d in sorted({r["dist"] for r in ok}):
        sub = [r["pix"]["block_max"] for r in ok if r["dist"] == d]
        counts = [sum(lo <= v < hi for v in sub) for lo, hi in zip(edges, edges[1:])]
        print(f"{d:<4} " + " ".join(f"{c:>7}" for c in counts))


if __name__ == "__main__":
    fire.Fire({"run": run, "histogram": histogram})
