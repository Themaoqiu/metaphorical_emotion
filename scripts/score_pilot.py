"""Score one reader's Layer 2 output against MET-Meme human labels."""
import json
import sys
from collections import Counter

sys.path.insert(0, ".")
from annotator.taxonomy import argmax_label, project  # noqa: E402

inp, l2 = sys.argv[1], sys.argv[2]
gold = {r["uid"]: r for r in map(json.loads, open(inp, encoding="utf-8"))}
POL = {"happiness": "positive", "love": "positive", "surprise": "positive",
       "anger": "negative", "sorrow": "negative", "fear": "negative", "hate": "negative"}

n = hit7 = hitpol = met_ok = 0
conf = Counter()
leaks = []
neutral_mass = []
for row in map(json.loads, open(l2, encoding="utf-8")):
    if not row.get("ok"):
        continue
    g = gold[row["uid"]]
    p = row["parsed"]
    dist = p["emotion_distribution"]
    pred7 = argmax_label(project(dist, "metmeme7"))
    n += 1
    hit7 += pred7 == g["gold_emotion"]
    hitpol += POL[pred7] == POL[g["gold_emotion"]]
    met_ok += bool(p.get("is_metaphor")) == bool(g["is_metaphor"])
    conf[(g["gold_emotion"], pred7)] += 1
    neutral_mass.append(dist.get("neutral", 0.0))
    cap = p.get("literal_caption", "").lower()
    bad = [w for w in ("ironic", "irony", "sarcas", "metaphor", "symboli", "represents", "implies", "conveys", "suggesting", "frustrat", "exhaust") if w in cap]
    if bad:
        leaks.append((row["uid"], bad))

print(f"n={n}")
print(f"7-class acc (hub -> metmeme7 projection): {hit7}/{n} = {hit7/n:.2f}")
print(f"polarity acc:                          {hitpol}/{n} = {hitpol/n:.2f}")
print(f"metaphor flag agreement:               {met_ok}/{n} = {met_ok/n:.2f}")
print(f"mean neutral mass in hub dist:         {sum(neutral_mass)/n:.3f}  (argmax=neutral would be invisible after projection)")
print("\nconfusions (gold -> pred), errors only:")
for (g, p), c in sorted(conf.items(), key=lambda x: -x[1]):
    if g != p:
        print(f"  {g:10} -> {p:10} x{c}")
print(f"\ncaption leak candidates: {len(leaks)}")
for uid, words in leaks:
    print("  ", uid, words)
