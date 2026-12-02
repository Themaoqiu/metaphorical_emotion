"""Does aggregating multiple readers beat the best single reader?

Compares, against MET-Meme human labels on the same slice:
  - each reader alone
  - plain average of reader distributions
  - Dawid-Skene aggregation
on 7-class (hub -> metmeme7 projection), polarity, and metaphor-flag agreement.

python scripts/eval_aggregation.py <input.jsonl> <layer2_a.jsonl> [layer2_b.jsonl ...]
"""
import json
import sys
from collections import Counter, defaultdict

sys.path.insert(0, ".")
from annotator.aggregate import average_votes, dawid_skene  # noqa: E402
from annotator.taxonomy import argmax_label, project  # noqa: E402

POL = {"happiness": "positive", "love": "positive", "surprise": "positive",
       "anger": "negative", "sorrow": "negative", "fear": "negative", "hate": "negative"}


def score(pred_by_uid, gold, name):
    n = hit7 = hitpol = 0
    errs = Counter()
    for uid, pred7 in pred_by_uid.items():
        g = gold[uid]["gold_emotion"]
        n += 1
        hit7 += pred7 == g
        hitpol += POL[pred7] == POL[g]
        if pred7 != g:
            errs[(g, pred7)] += 1
    return {"name": name, "n": n, "acc7": hit7 / n if n else 0.0,
            "pol": hitpol / n if n else 0.0, "errs": errs}


def main() -> None:
    inp, *reader_files = sys.argv[1:]
    gold = {r["uid"]: r for r in map(json.loads, open(inp, encoding="utf-8"))}

    dists = defaultdict(dict)   # uid -> reader -> hub distribution
    metaphor = defaultdict(dict)
    for path in reader_files:
        for row in map(json.loads, open(path, encoding="utf-8")):
            if not row.get("ok"):
                continue
            uid, reader = row["uid"], row["reader"]
            p = row["parsed"]
            dists[uid][reader] = p["emotion_distribution"]
            metaphor[uid][reader] = bool(p.get("is_metaphor"))
    readers = sorted({r for d in dists.values() for r in d})
    # Only uids every reader answered, so the comparison is paired.
    common = {u: d for u, d in dists.items() if len(d) == len(readers) and u in gold}
    print(f"readers: {readers}")
    print(f"uids with all readers: {len(common)} (of {len(gold)} gold)\n")
    if not common:
        raise SystemExit("no overlapping uids")

    rows = []
    for reader in readers:
        rows.append(score({u: argmax_label(project(d[reader], "metmeme7")) for u, d in common.items()}, gold, reader))
    rows.append(score({u: argmax_label(project(average_votes(list(d.values())), "metmeme7")) for u, d in common.items()}, gold, "AVERAGE"))
    try:
        post = dawid_skene({u: d for u, d in common.items()})
        rows.append(score({u: argmax_label(project(post[u], "metmeme7")) for u in common}, gold, "DAWID-SKENE"))
    except ValueError as exc:
        print(f"[skip Dawid-Skene] {exc}\n")
        post = None

    print(f"{'method':<14} {'n':>5} {'7-class':>9} {'polarity':>9}")
    for r in rows:
        print(f"{r['name']:<14} {r['n']:>5} {r['acc7']:>9.3f} {r['pol']:>9.3f}")

    best_single = max(rows[: len(readers)], key=lambda r: r["acc7"])
    if post is None:
        return
    ds = rows[-1]
    print(f"\nbest single reader: {best_single['name']} 7-class {best_single['acc7']:.3f}")
    print(f"Dawid-Skene minus best single: {ds['acc7'] - best_single['acc7']:+.3f} (7-class), "
          f"{ds['pol'] - best_single['pol']:+.3f} (polarity)")

    # Paired sign test, DS vs best single reader.
    from math import comb
    bs = {u: argmax_label(project(common[u][best_single["name"]], "metmeme7")) for u in common}
    dsp = {u: argmax_label(project(post[u], "metmeme7")) for u in common}
    only_ds = sum(1 for u in common if dsp[u] == gold[u]["gold_emotion"] != bs[u])
    only_bs = sum(1 for u in common if bs[u] == gold[u]["gold_emotion"] != dsp[u])
    k, tot = min(only_ds, only_bs), only_ds + only_bs
    p = min(1.0, 2 * sum(comb(tot, i) for i in range(k + 1)) / 2 ** tot) if tot else 1.0
    print(f"discordant: DS-only correct {only_ds}, single-only correct {only_bs}, sign test p={p:.3f}")

    if len(readers) > 1:
        agree = sum(1 for u in common if len({metaphor[u][r] for r in readers}) == 1)
        print(f"\nreaders agree on metaphor flag: {agree}/{len(common)} = {agree/len(common):.2f}")
    print("\ntop DS confusions:", dict(rows[-1]["errs"].most_common(6)))


if __name__ == "__main__":
    main()
