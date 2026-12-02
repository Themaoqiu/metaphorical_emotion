"""Layer 0 step 2: find training images that duplicate a bench image.

Exact match = identical sha1. Near match = pHash Hamming distance <= threshold.
Only training-side occurrences are ever marked; benches stay complete.

`calibrate` prints the distance histogram of each train image's nearest bench
image so the threshold is chosen from data, and dumps pairs at each distance for
visual spot-checking. `apply` writes the drop list.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import fire


def _load(index_dir: str) -> List[dict]:
    rows = []
    for part in sorted(Path(index_dir).glob("*.jsonl")):
        with open(part, encoding="utf-8") as handle:
            rows.extend(json.loads(line) for line in handle)
    return rows


def _nearest_bench(rows: List[dict], max_dist: int) -> Dict[int, Tuple[int, int]]:
    """For each train row index: (distance, bench row index) of its nearest bench
    image, limited to distance <= max_dist. Multi-index hashing on 4 x 16-bit bands:
    two 64-bit hashes within distance d<=15 must share at least one band exactly
    (pigeonhole), so band buckets give exact results up to max_dist=15."""
    assert max_dist <= 15
    bench = [(i, int(r["phash"], 16)) for i, r in enumerate(rows) if r["role"] == "bench" and r["phash"]]
    buckets: List[Dict[int, List[Tuple[int, int]]]] = [defaultdict(list) for _ in range(4)]
    for i, h in bench:
        for b in range(4):
            buckets[b][(h >> (16 * b)) & 0xFFFF].append((i, h))
    best: Dict[int, Tuple[int, int]] = {}
    for j, r in enumerate(rows):
        if r["role"] != "train" or not r["phash"]:
            continue
        h = int(r["phash"], 16)
        seen = set()
        for b in range(4):
            for i, bh in buckets[b].get((h >> (16 * b)) & 0xFFFF, ()):
                if i in seen:
                    continue
                seen.add(i)
                d = bin(h ^ bh).count("1")
                if d <= max_dist and (j not in best or d < best[j][0]):
                    best[j] = (d, i)
    return best


def calibrate(index_dir: str = "output/dedup/index", out_dir: str = "output/dedup", max_dist: int = 15) -> None:
    rows = _load(index_dir)
    out = Path(out_dir)
    bench_sha = defaultdict(list)
    for i, r in enumerate(rows):
        if r["role"] == "bench":
            bench_sha[r["sha1"]].append(i)
    exact = [j for j, r in enumerate(rows) if r["role"] == "train" and r["sha1"] in bench_sha]
    print(f"index rows: {len(rows)}  train: {sum(r['role']=='train' for r in rows)}  bench: {sum(r['role']=='bench' for r in rows)}")
    print(f"exact sha1 duplicates (train side): {len(exact)}  by dataset: {dict(Counter(rows[j]['dataset'] for j in exact))}")

    best = _nearest_bench(rows, max_dist)
    hist = Counter(d for d, _ in best.values())
    print("\nnearest-bench pHash distance for train images (only those <= %d):" % max_dist)
    for d in range(max_dist + 1):
        print(f"  d={d:2d}: {hist.get(d, 0)}")

    # Pairs per distance for visual spot-checks.
    samples = defaultdict(list)
    for j, (d, i) in best.items():
        if len(samples[d]) < 12:
            samples[d].append({"dist": d, "train": rows[j], "bench": rows[i]})
    with open(out / "calibration_pairs.jsonl", "w", encoding="utf-8") as handle:
        for d in sorted(samples):
            for item in samples[d]:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"\nspot-check pairs -> {out / 'calibration_pairs.jsonl'}")


def candidates(max_dist: int = 10, index_dir: str = "output/dedup/index", out_path: str = "output/dedup/candidates.jsonl") -> None:
    """Dump every train image whose nearest bench image is within max_dist, for
    pixel-level verification (pHash alone confuses templates with duplicates)."""
    rows = _load(index_dir)
    best = _nearest_bench(rows, max_dist)
    with open(out_path, "w", encoding="utf-8") as handle:
        for j, (d, i) in sorted(best.items()):
            handle.write(json.dumps({"dist": d, "train": rows[j], "bench": rows[i]}, ensure_ascii=False) + "\n")
    print(f"{len(best)} candidate pairs (pHash <= {max_dist}) -> {out_path}")


def apply(
    threshold: int = 2,
    max_block_diff: float = 50.0,
    verified_path: str = "output/dedup/verified.jsonl",
    index_dir: str = "output/dedup/index",
    out_dir: str = "output/dedup",
) -> None:
    """Drop a training image when it duplicates a bench image.

    duplicate = identical bytes, OR (pHash distance <= threshold AND pixel
    block_max < max_block_diff). The pixel test is what separates a re-encoded
    copy (small differences everywhere) from the same meme template carrying
    different text (large differences in the text blocks); pHash alone cannot.
    Calibrated by eye on contact sheets: at d<=2, block_max < 30 were all copies,
    >= 50 were all template reuses, 30-50 were copies or one-word edits.
    """
    rows = _load(index_dir)
    bench_sha = {r["sha1"] for r in rows if r["role"] == "bench"}
    pix = {}
    for item in map(json.loads, open(verified_path, encoding="utf-8")):
        if item.get("pix"):
            t = item["train"]
            pix[(t["dataset"], t["key"])] = (item["dist"], item["pix"]["block_max"], item["bench"])

    drops, kept_templates = [], 0
    for r in rows:
        if r["role"] != "train":
            continue
        hit = pix.get((r["dataset"], r["key"]))
        reason, bench = None, None
        if r["sha1"] in bench_sha:
            reason = "exact"
            bench = hit[2] if hit else None
        elif hit and hit[0] <= threshold:
            if hit[1] < max_block_diff:
                reason, bench = "near-copy", hit[2]
            else:
                kept_templates += 1
        if reason:
            drops.append({
                "dataset": r["dataset"], "split": r["split"], "key": r["key"], "sha1": r["sha1"],
                "reason": reason,
                "dist": hit[0] if hit else 0,
                "block_max": round(hit[1], 1) if hit else 0.0,
                "bench_dataset": bench["dataset"] if bench else None,
                "bench_split": bench.get("split") if bench else None,
                "bench_key": bench["key"] if bench else None,
            })
    out = Path(out_dir) / "drop_train.jsonl"
    with open(out, "w", encoding="utf-8") as handle:
        for item in drops:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"train images to drop: {len(drops)} -> {out}")
    print("by reason:", dict(Counter(d["reason"] for d in drops)))
    print("by train dataset:", dict(Counter(d["dataset"] for d in drops)))
    print("train -> bench:", dict(Counter((d["dataset"], d["bench_dataset"], d["bench_split"] or "") for d in drops).most_common()))
    print(f"kept as template reuse (pHash <= {threshold} but block_max >= {max_block_diff}): {kept_templates}")


def train_groups(threshold: int = 2, index_dir: str = "output/dedup/index", out_path: str = "output/dedup/train_groups.jsonl") -> None:
    """Union-find over training images within pHash <= threshold of each other.

    Layer 5 must keep a whole group on one side of the SFT/RL split (otherwise RL
    gains partly come from images SFT already saw) and count each group once when
    balancing."""
    rows = [r for r in _load(index_dir) if r["role"] == "train" and r["phash"]]
    parent = list(range(len(rows)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    buckets: List[Dict[int, List[int]]] = [defaultdict(list) for _ in range(4)]
    hashes = [int(r["phash"], 16) for r in rows]
    for i, h in enumerate(hashes):
        for b in range(4):
            band = (h >> (16 * b)) & 0xFFFF
            for j in buckets[b][band]:
                if bin(h ^ hashes[j]).count("1") <= threshold:
                    parent[find(i)] = find(j)
            buckets[b][band].append(i)

    groups: Dict[int, List[int]] = defaultdict(list)
    for i in range(len(rows)):
        groups[find(i)].append(i)
    multi = [g for g in groups.values() if len(g) > 1]
    with open(out_path, "w", encoding="utf-8") as handle:
        for gid, members in enumerate(sorted(groups.values(), key=len, reverse=True)):
            for i in members:
                r = rows[i]
                handle.write(json.dumps({"group": gid, "size": len(members), "dataset": r["dataset"], "split": r["split"], "key": r["key"], "sha1": r["sha1"]}) + "\n")
    cross = Counter(tuple(sorted({rows[i]["dataset"] for i in g})) for g in multi if len({rows[i]["dataset"] for i in g}) > 1)
    print(f"train images: {len(rows)}  groups: {len(groups)}  multi-member groups: {len(multi)}  images in them: {sum(map(len, multi))}")
    print("cross-dataset groups:", dict(cross.most_common(8)))
    print(f"-> {out_path}")


if __name__ == "__main__":
    fire.Fire({"calibrate": calibrate, "candidates": candidates, "apply": apply, "train_groups": train_groups})
