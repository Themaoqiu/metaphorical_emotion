"""Label-stratified sample that excludes uids already used in earlier rounds.

python scripts/sample_disjoint.py <src.jsonl> <out.jsonl> <n> <seed> [exclude1.jsonl ...]
"""
import json
import random
import sys
from collections import Counter, defaultdict

src, out, n, seed, *excludes = sys.argv[1:]
n, seed = int(n), int(seed)
used = set()
for path in excludes:
    used |= {json.loads(line)["uid"] for line in open(path, encoding="utf-8")}
rows = [r for r in map(json.loads, open(src, encoding="utf-8")) if r["uid"] not in used]
rng = random.Random(seed)
by_label = defaultdict(list)
for r in rows:
    by_label[r["gold_emotion"]].append(r)
labels = sorted(by_label)
per = n // len(labels)
picked = []
for lab in labels:
    pool = by_label[lab]
    rng.shuffle(pool)
    picked += pool[:per]
rng.shuffle(picked)
with open(out, "w", encoding="utf-8") as f:
    for r in picked:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(picked), "->", out, "| excluded", len(used))
print("labels:", dict(Counter(r["gold_emotion"] for r in picked)))
print("metaphor:", dict(Counter(r["is_metaphor"] for r in picked)), "| lang:", dict(Counter(r["lang"] for r in picked)))
