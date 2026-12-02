"""Stratified pilot sample from MET-Meme train.

Allocates per label first (every label gets an equal share), then alternates
metaphor/literal and zh/en within each label, so small pilots still cover all
labels instead of exhausting the first few cells in sorted order.
"""
import json
import random
import sys
from collections import Counter, defaultdict

src, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = [json.loads(line) for line in open(src, encoding="utf-8")]
rng = random.Random(0)

by_label = defaultdict(lambda: defaultdict(list))
for r in rows:
    by_label[r["gold_emotion"]][(r["is_metaphor"], r["lang"])].append(r)
for cells in by_label.values():
    for cell in cells.values():
        rng.shuffle(cell)

labels = sorted(by_label)
quota = {lab: n // len(labels) for lab in labels}
for lab in labels[: n % len(labels)]:
    quota[lab] += 1

picked = []
for lab in labels:
    cells = by_label[lab]
    order = sorted(cells)  # (False,en) (False,zh) (True,en) (True,zh)
    i = 0
    while quota[lab] > 0 and any(cells[k] for k in order):
        k = order[i % len(order)]
        if cells[k]:
            picked.append(cells[k].pop())
            quota[lab] -= 1
        i += 1

with open(out, "w", encoding="utf-8") as f:
    for r in picked:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(picked), "->", out)
print("labels:", dict(Counter(r["gold_emotion"] for r in picked)))
print("metaphor:", dict(Counter(r["is_metaphor"] for r in picked)), "| lang:", dict(Counter(r["lang"] for r in picked)))
