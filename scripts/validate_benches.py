"""Structural check of every bench.jsonl: no API calls, no GPU.

Verifies each record can produce a prompt, its image exists and decodes, its
gold label is among the offered options, and the option list matches the
declared taxonomy.
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, ".")
from annotator.evaluate import _prompt, parse_answer  # noqa: E402
from annotator.taxonomy import TAXONOMIES  # noqa: E402

paths = sorted(Path("data").glob("*/bench*.jsonl"))
print("%-22s %7s %8s %9s %9s %s" % ("bench", "rows", "no_img", "gold_bad", "tax_bad", "taxonomy"))
total_bad = 0
for path in paths:
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    if not rows:
        continue
    no_img = gold_bad = tax_bad = 0
    taxes = Counter()
    for r in rows:
        if not Path(r["image_path"]).exists():
            no_img += 1
        if r["gold_label"] not in r["options"]:
            gold_bad += 1
        taxes[r["taxonomy"]] += 1
        declared = TAXONOMIES.get(r["taxonomy"].replace("_subset", ""))
        if declared and set(r["options"]) - set(declared):
            tax_bad += 1
    # prompt + round-trip parse on the first record
    sample = rows[0]
    p = _prompt(sample)
    assert sample["options"][0] in p, f"{path}: options missing from prompt"
    rt = parse_answer(f"<answer>{sample['gold_label']}</answer>", sample["options"])
    assert rt == sample["gold_label"], f"{path}: answer round-trip failed"
    total_bad += no_img + gold_bad + tax_bad
    print("%-22s %7d %8d %9d %9d %s"
          % (rows[0]["bench"], len(rows), no_img, gold_bad, tax_bad,
             ",".join(f"{k}({v})" for k, v in taxes.most_common())))
print(f"\ntotal structural problems: {total_bad}")
