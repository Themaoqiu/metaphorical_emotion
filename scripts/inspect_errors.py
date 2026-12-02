"""Print each pilot error with gold metadata, reader hub distribution, OCR text and caption."""
import json
import sys

sys.path.insert(0, ".")
from annotator.taxonomy import argmax_label, project  # noqa: E402

HUB_TO_7 = {"joy": "happiness", "sadness": "sorrow", "anger": "anger", "fear": "fear",
            "love": "love", "surprise": "surprise", "disgust": "hate"}

inp, l2 = sys.argv[1], sys.argv[2]
gold = {r["uid"]: r for r in map(json.loads, open(inp, encoding="utf-8"))}
flips = 0
for row in map(json.loads, open(l2, encoding="utf-8")):
    g, p = gold[row["uid"]], row["parsed"]
    d = p["emotion_distribution"]
    hub = argmax_label(d)
    pred7 = argmax_label(project(d, "metmeme7"))
    naive = HUB_TO_7.get(hub)
    if naive and naive != pred7:
        flips += 1
        print(f"!! projection flip: hub argmax {hub} -> naive {naive}, projected {pred7}  ({row['uid']})")
    if pred7 == g["gold_emotion"]:
        continue
    top = [(k, round(v, 2)) for k, v in sorted(d.items(), key=lambda kv: -kv[1])[:3]]
    meta = g["meta"]
    print(f"--- {row['uid']} [{g['lang']}] gold={g['gold_emotion']} ({meta['sentiment_degree']}, {meta['intention']}) metaphor={g['is_metaphor']}")
    print(f"    hub_top={top} -> pred={pred7}")
    print(f"    text: {g['ocr_text'][:100]!r}")
    print(f"    cap : {p['literal_caption'][:160]}")
print(f"\nprojection flips (hub argmax disagrees with projected label): {flips}")
