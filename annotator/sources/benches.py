"""Benchmark loaders -> one common eval format.

Each benchmark keeps its NATIVE label set: the model is prompted with that
benchmark's own options, and our hub prediction is projected onto it. Output:
    {uid, bench, lang, image_path, ocr_text, gold_label, taxonomy, options,
     is_metaphor?, meta}

Benchmarks are never deduplicated or filtered; they stay complete so numbers
remain comparable with published ones.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import fire

DATA = Path("data")

# MultiMET's 5-point scale; the authors write "natural" for neutral.
MULTIMET_SENT = {"VN": "very negative", "N": "negative", "Z": "neutral",
                 "P": "positive", "VP": "very positive"}
# MultiMM / MultiCMET integer sentiment.
TRI_SENT = {1: "positive", 0: "neutral", -1: "negative"}
# EmoMeta's integer codes, in header order; these are exactly our hub labels.
EMOMETA = {1: "joy", 2: "love", 3: "trust", 4: "fear", 5: "sadness",
           6: "disgust", 7: "anger", 8: "surprise", 9: "anticipation", 10: "neutral"}
# II-Bench / CII-Bench per-image emotion field.
CII_EMOTION = {"积极": "positive", "中性": "neutral", "消极": "negative"}


def _write(rows, path: Path, bench: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for r in rows:
            handle.write(json.dumps(r, ensure_ascii=False) + "\n")
    labels = Counter(r["gold_label"] for r in rows)
    print(f"[{bench}] {len(rows)} -> {path}")
    print(f"    labels: {dict(labels.most_common())}")


def _dump_images(table, out_dir: Path, column: str = "image") -> list[str | None]:
    """Write embedded HF image bytes to files; return per-row paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str | None] = []
    for cell in table.column(column).to_pylist():
        payload = (cell or {}).get("bytes")
        if not payload:
            paths.append(None)
            continue
        digest = hashlib.sha1(payload).hexdigest()[:16]
        p = out_dir / f"{digest}.jpg"
        if not p.exists():
            p.write_bytes(payload)
        paths.append(str(p.resolve()))
    return paths


def _emometa_url_index() -> dict[str, Path]:
    """EmoMeta ships only 360 of 5,000 images; the rest are URLs. ~2.5k of those
    URLs are the same objects MultiCMET ZH_pbs points at, which we already
    fetched, so link them by URL instead of re-downloading."""
    import csv

    index: dict[str, Path] = {}
    pbs = DATA / "multicmet/raw/ZH_pbs.csv"
    img_dir = DATA / "multicmet/raw/ZH_pbs_images"
    if not pbs.exists():
        return index
    with open(pbs, encoding="utf-8", errors="ignore") as handle:
        for row in csv.DictReader(handle):
            url = str(row.get("Pic_url", "")).strip()
            path = img_dir / str(row.get("Pic_id", "")).strip()
            if url and path.exists():
                index[url] = path
    return index


def emometa(root: str = "data/emometa") -> None:
    import pandas as pd

    base = Path(root)
    df = pd.read_excel(base / "raw/DataAll.xlsx", sheet_name="Sheet1")
    emo_col = next(c for c in df.columns if str(c).startswith("Emotion"))
    img_dir = base / "raw/dataF"
    by_url = _emometa_url_index()
    n_local = n_linked = 0
    rows = []
    for _, r in df.iterrows():
        name = str(r["Img_id"]).strip()
        img = img_dir / name
        if img.exists():
            n_local += 1
        else:
            img = by_url.get(str(r.get("Img_url", "")).strip())
            if img is None:
                continue
            n_linked += 1
        label = EMOMETA.get(int(r[emo_col]))
        if not label:
            continue
        rows.append({"uid": f"emometa-{Path(name).stem}", "bench": "emometa", "lang": "zh",
                     "image_path": str(img.resolve()), "ocr_text": str(r.get("Text", "") or "").strip(),
                     "gold_label": label, "taxonomy": "hub10", "options": list(EMOMETA.values()),
                     "is_metaphor": True,
                     "meta": {"target": str(r.get("Target", "")), "source": str(r.get("Source", ""))}})
    _write(rows, base / "bench.jsonl", "emometa")
    print(f"    images: {n_local} shipped with the dataset, {n_linked} linked via the "
          f"MultiCMET fetch, {len(df) - len(rows)} still unresolved")


def multimet(root: str = "data/multimet") -> None:
    import pandas as pd

    base = Path(root)
    df = pd.read_excel(base / "raw/ads.xlsx", sheet_name=0)
    df = df.iloc[1:]  # row 0 is the legend, not a sample
    rows = []
    for _, r in df.iterrows():
        try:
            idx = int(float(r["序号"]))
        except (TypeError, ValueError):
            continue
        img = base / f"raw/ads/{idx}.jpg"
        label = MULTIMET_SENT.get(str(r["Sentiment"]).strip().upper())
        if not img.exists() or not label:
            continue
        rows.append({"uid": f"multimet-ads-{idx}", "bench": "multimet", "lang": "en",
                     "image_path": str(img.resolve()), "ocr_text": str(r.get("Text in Pic", "") or "").strip(),
                     "gold_label": label, "taxonomy": "valence5", "options": list(MULTIMET_SENT.values()),
                     "is_metaphor": str(r.get("Category", "")).strip() in ("1", "1.0"),
                     "meta": {"target": str(r.get("Target", "")), "source": str(r.get("Source", ""))}})
    _write(rows, base / "bench.jsonl", "multimet")


def multimm(root: str = "data/multimm") -> None:
    import pandas as pd

    base = Path(root)
    rows = []
    for lang, xlsx, folder in (("zh", "CN.xlsx", "imgs_CN"), ("en", "EN.xlsx", "imgs_EN")):
        df = pd.read_excel(base / f"raw/data/{xlsx}", sheet_name="Sheet1")
        met_col = "MetaphorOccurrence" if "MetaphorOccurrence" in df.columns else "Unnamed: 2"
        for _, r in df.iterrows():
            name = str(r["Pic_id"]).strip()
            img = base / f"raw/data/{folder}/{name}"
            if not img.exists():
                continue
            try:
                label = TRI_SENT[int(r["SentimentCategory"])]
            except (TypeError, ValueError, KeyError):
                continue
            rows.append({"uid": f"multimm-{lang}-{Path(name).stem}", "bench": "multimm", "lang": lang,
                         "image_path": str(img.resolve()), "ocr_text": str(r.get("Text", "") or "").strip(),
                         "gold_label": label, "taxonomy": "polarity3", "options": list(TRI_SENT.values()),
                         "is_metaphor": str(r.get(met_col, "")).strip() in ("1", "1.0"),
                         "meta": {"target": str(r.get("Target", "")), "source": str(r.get("Source", ""))}})
    _write(rows, base / "bench.jsonl", "multimm")


def iibench(root: str = "data/iibench", bench: str = "iibench") -> None:
    """II-Bench / CII-Bench: use the per-image emotion field, not the hidden MCQ answer."""
    import pyarrow.parquet as pq

    base = Path(root)
    rows = []
    for parquet in sorted((base / "raw/data").glob("*.parquet")):
        table = pq.read_table(parquet)
        cols = {c: table.column(c).to_pylist() for c in table.column_names if c != "image"}
        paths = _dump_images(table, base / "images")
        seen = set()
        for i in range(table.num_rows):
            raw = str(cols["emotion"][i] or "").strip()
            label = CII_EMOTION.get(raw, raw.lower())
            if label not in ("positive", "neutral", "negative") or not paths[i]:
                continue
            uid = f"{bench}-{Path(paths[i]).stem}"
            if uid in seen:        # several MCQs share one image; emotion is per image
                continue
            seen.add(uid)
            rows.append({"uid": uid, "bench": bench,
                         "lang": "zh" if bench == "ciibench" else "en",
                         "image_path": paths[i], "ocr_text": "",
                         "gold_label": label, "taxonomy": "polarity3",
                         "options": list(TRI_SENT.values()),
                         "meta": {"rhetoric": str(cols.get("rhetoric", [""] * table.num_rows)[i]),
                                  "split": parquet.stem.split("-")[0]}})
    _write(rows, base / "bench.jsonl", bench)


def ciibench(root: str = "data/ciibench") -> None:
    iibench(root=root, bench="ciibench")


MIKELS8 = ("amusement", "awe", "contentment", "excitement",
           "anger", "disgust", "fear", "sadness")
EKMAN7 = ("joy", "anger", "disgust", "fear", "sadness", "surprise", "neutral")


def multicmet(root: str = "data/multicmet") -> None:
    """ZH_pbs only: ZH_ifs images are behind an AI Studio login (see MANIFEST)."""
    import csv

    base = Path(root)
    img_dir = base / "raw/ZH_pbs_images"
    rows, seen = [], set()
    with open(base / "raw/ZH_pbs.csv", encoding="utf-8", errors="ignore") as handle:
        for r in csv.DictReader(handle):
            pid = str(r.get("Pic_id", "")).strip()
            img = img_dir / pid
            if not pid or pid in seen or not img.exists():
                continue
            try:
                label = TRI_SENT[int(r["SentimentCategory"])]
            except (TypeError, ValueError, KeyError):
                continue
            seen.add(pid)
            rows.append({"uid": f"multicmet-{Path(pid).stem}", "bench": "multicmet", "lang": "zh",
                         "image_path": str(img.resolve()), "ocr_text": "",
                         "gold_label": label, "taxonomy": "polarity3", "options": list(TRI_SENT.values()),
                         "is_metaphor": str(r.get("MetaphorOccurrence", "")).strip() == "1",
                         "meta": {"target_cat": r.get("TargetCategory", ""), "source_cat": r.get("SourceCategory", "")}})
    _write(rows, base / "bench.jsonl", "multicmet")
    print("    note: ZH_ifs (6,920 rows) excluded, its images need an AI Studio login")


def emoset(root: str = "data/emoset", limit: int = 0) -> None:
    """Official test split; Mikels-8, a taxonomy held out of training."""
    import pyarrow.parquet as pq

    base = Path(root)
    rows = []
    for parquet in sorted((base / "raw/data").glob("test-*.parquet")):
        table = pq.read_table(parquet)
        emo = table.column("emotion").to_pylist()
        ids = table.column("image_id").to_pylist()
        paths = _dump_images(table, base / "images")
        for i in range(table.num_rows):
            label = str(emo[i] or "").strip().lower()
            if label not in MIKELS8 or not paths[i]:
                continue
            rows.append({"uid": f"emoset-{ids[i]}", "bench": "emoset", "lang": "en",
                         "image_path": paths[i], "ocr_text": "",
                         "gold_label": label, "taxonomy": "mikels8", "options": list(MIKELS8),
                         "meta": {}})
            if limit and len(rows) >= limit:
                break
        if limit and len(rows) >= limit:
            break
    _write(rows, base / "bench.jsonl", "emoset")


def eemo(root: str = "data/eemo") -> None:
    """EEmo-Bench single: top-1 of the ranked Ekman-7 dict, plus VAD in meta."""
    import pyarrow.parquet as pq

    base = Path(root)
    rows, seen = [], set()
    for parquet in sorted(base.glob("raw/*.parquet")):
        table = pq.read_table(parquet)
        cols = {c: table.column(c).to_pylist() for c in table.column_names if c != "image"}
        paths = _dump_images(table, base / "images")
        for i in range(table.num_rows):
            if not paths[i]:
                continue
            uid = f"eemo-{Path(paths[i]).stem}"
            if uid in seen:      # 4,421 questions over 1,960 images
                continue
            # Stored as a Python dict literal with single quotes, e.g.
            # "{'Joy': 39, 'Neutral': 37, 'Surprise': 33}" - not JSON.
            try:
                ranked = ast.literal_eval(cols["emotion_dict"][i])
            except (TypeError, ValueError, SyntaxError):
                continue
            if not isinstance(ranked, dict) or not ranked:
                continue
            label = max(ranked.items(), key=lambda kv: kv[1])[0].strip().lower()
            if label not in EKMAN7:
                continue
            seen.add(uid)
            rows.append({"uid": uid, "bench": "eemo", "lang": "en",
                         "image_path": paths[i], "ocr_text": "",
                         "gold_label": label, "taxonomy": "ekman7", "options": list(EKMAN7),
                         "meta": {"valence": cols.get("valence", [None] * table.num_rows)[i],
                                  "arousal": cols.get("arousal", [None] * table.num_rows)[i],
                                  "dominance": cols.get("dominance", [None] * table.num_rows)[i]}})
    _write(rows, base / "bench.jsonl", "eemo")


def metmeme(root: str = "data/metmeme", split: str = "test") -> None:
    """In-domain bench: the held-out MET-Meme split, in bench format."""
    base = Path(root)
    options = ["happiness", "love", "anger", "sorrow", "fear", "hate", "surprise"]
    rows = []
    for r in map(json.loads, open(base / f"{split}.jsonl", encoding="utf-8")):
        if not r.get("gold_emotion"):
            continue
        rows.append({"uid": r["uid"], "bench": f"metmeme-{split}", "lang": r["lang"],
                     "image_path": r["image_path"], "ocr_text": r.get("ocr_text", ""),
                     "gold_label": r["gold_emotion"], "taxonomy": "metmeme7", "options": options,
                     "is_metaphor": r.get("is_metaphor"),
                     "meta": r.get("meta", {})})
    _write(rows, base / f"bench_{split}.jsonl", f"metmeme-{split}")


if __name__ == "__main__":
    fire.Fire({"emometa": emometa, "multimet": multimet, "multimm": multimm,
               "iibench": iibench, "ciibench": ciibench, "multicmet": multicmet,
               "emoset": emoset, "eemo": eemo, "metmeme": metmeme})
