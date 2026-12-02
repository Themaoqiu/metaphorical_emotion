"""Show reader errors for given gold labels: python scripts/show_errors.py <input> <layer2> love hate"""
import json
import sys

sys.path.insert(0, ".")
from annotator.taxonomy import argmax_label, project  # noqa: E402

inp, l2, labels = sys.argv[1], sys.argv[2], set(sys.argv[3:])
gold = {r["uid"]: r for r in map(json.loads, open(inp, encoding="utf-8"))}
shown = {lab: 0 for lab in labels}
for row in map(json.loads, open(l2, encoding="utf-8")):
    if not row.get("ok"):
        continue
    g = gold[row["uid"]]
    lab = g["gold_emotion"]
    dist = row["parsed"]["emotion_distribution"]
    pred = argmax_label(project(dist, "metmeme7"))
    if lab in shown and pred != lab and shown[lab] < 6:
        shown[lab] += 1
        top = [(k, round(v, 2)) for k, v in sorted(dist.items(), key=lambda kv: -kv[1])[:3]]
        print(f"[{lab}->{pred}] [{g['lang']}] {g['meta']['sentiment_degree']}  hub={top}")
        print(f"     text={g['ocr_text'][:90]!r}")
