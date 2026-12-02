"""Summarise Layer 0 output for the record (written to output/dedup/REPORT.md)."""
import json
from collections import Counter

drops = [json.loads(l) for l in open("output/dedup/drop_train.jsonl")]
groups = [json.loads(l) for l in open("output/dedup/train_groups.jsonl")]
index_train = Counter()
import glob
for p in glob.glob("output/dedup/index/*.jsonl"):
    for l in open(p):
        r = json.loads(l)
        if r["role"] == "train":
            index_train[r["dataset"]] += 1
dropped = Counter(d["dataset"] for d in drops)
lines = ["# Layer 0 dedup report", "", "| train dataset | images | dropped (dup of a bench image) | kept |", "|---|---|---|---|"]
for ds in sorted(index_train):
    lines.append(f"| {ds} | {index_train[ds]} | {dropped.get(ds, 0)} | {index_train[ds] - dropped.get(ds, 0)} |")
lines += ["", "Rule: identical bytes, or pHash distance <= 2 AND pixel block_max < 50 (see annotator/dedup/match.py apply).", "",
          "Train-train near-duplicate groups (pHash <= 2) are in train_groups.jsonl; Layer 5 keeps each group on one side of the SFT/RL split."]
open("output/dedup/REPORT.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
