"""Is the resolvable EmoMeta subset representative of the full 5,000?"""
import collections
import json

FULL = {"anticipation": 1058, "fear": 964, "neutral": 678, "disgust": 435, "anger": 365,
        "love": 363, "surprise": 330, "trust": 307, "sadness": 251, "joy": 249}
sub = collections.Counter(json.loads(l)["gold_label"] for l in open("data/emometa/bench.jsonl"))
tf, ts = sum(FULL.values()), sum(sub.values())
print("%-14s %7s %8s %8s" % ("label", "full%", "subset%", "delta"))
worst = 0.0
for k in sorted(FULL, key=lambda x: -FULL[x]):
    f, s = 100 * FULL[k] / tf, 100 * sub.get(k, 0) / ts
    worst = max(worst, abs(f - s))
    print("%-14s %6.1f%% %7.1f%% %+7.1f" % (k, f, s, s - f))
print(f"\nsubset n={ts} of {tf}; largest proportion shift {worst:.1f} points")
