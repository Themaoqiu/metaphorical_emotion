"""Layer 0 step 1: build a perceptual-hash index over every dataset's images.

One row per image occurrence: (dataset, role, split, key, sha1, phash).
  role = "bench" (OOD benches and MET-Meme val/test: never trained on)
       | "train" (candidate training data)
  key  = a stable per-dataset reference (file path, or parquet file + row index)

Two storage kinds are handled:
  dir     -> image files on disk
  parquet -> HF Image struct {bytes, path} embedded in a column

Hashing is resumable per dataset: an existing output part file is skipped.
"""
from __future__ import annotations

import hashlib
import io
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import fire

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"}


@dataclass(frozen=True)
class Source:
    dataset: str
    role: str              # "bench" | "train"
    kind: str              # "dir" | "parquet"
    pattern: str           # glob relative to data/<dataset>/
    split: str = ""
    column: str = "image"


# MET-Meme: train is a training source; validation/test are the in-domain bench.
SOURCES: Tuple[Source, ...] = (
    # ---- benches (never trained on) ----
    Source("metmeme", "bench", "parquet", "validation-*.parquet", "validation"),
    Source("metmeme", "bench", "parquet", "test-*.parquet", "test"),
    Source("multimet", "bench", "dir", "raw/ads/*"),
    Source("multimet", "bench", "dir", "raw/Facebook_pic_solved/*"),
    Source("multimet", "bench", "dir", "raw/Twitter_pic_solved/*"),
    Source("multimm", "bench", "dir", "raw/data/imgs_CN/*"),
    Source("multimm", "bench", "dir", "raw/data/imgs_EN/*"),
    Source("emometa", "bench", "dir", "raw/dataF/*"),
    Source("multicmet", "bench", "dir", "raw/ZH_pbs_images/*"),
    Source("iibench", "bench", "parquet", "raw/data/*.parquet"),
    Source("ciibench", "bench", "parquet", "raw/data/*.parquet"),
    Source("emoset", "bench", "parquet", "raw/data/test-*.parquet", "test"),
    Source("eemo", "bench", "parquet", "raw/*.parquet"),
    # ---- training candidates ----
    Source("metmeme", "train", "parquet", "train-*.parquet", "train"),
    Source("mood", "train", "dir", "raw/extracted/meme_emotion/final/*"),
    Source("memotion", "train", "parquet", "raw/data/*.parquet"),
    Source("memecap", "train", "dir", "raw/extracted/memes/*"),
    Source("hummus", "train", "dir", "raw/capcon_images/*"),
    Source("nycartoon", "train", "parquet", "raw/explanation/*.parquet"),
    Source("semeval21t6", "train", "dir", "raw/extracted/*/*"),
)


def _phash_bytes(payload: bytes) -> Optional[str]:
    import imagehash
    from PIL import Image, ImageOps

    try:
        with Image.open(io.BytesIO(payload)) as img:
            img.seek(0)  # first frame of GIFs
            img = ImageOps.exif_transpose(img).convert("RGB")
            return str(imagehash.phash(img, hash_size=8))
    except Exception:
        return None


def _hash_file(path: str) -> Tuple[str, Optional[str], Optional[str]]:
    payload = Path(path).read_bytes()
    return path, hashlib.sha1(payload).hexdigest(), _phash_bytes(payload)


def _iter_parquet(path: Path, column: str) -> Iterator[Tuple[str, bytes]]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    row = 0
    for batch in pf.iter_batches(columns=[column], batch_size=256):
        for cell in batch.column(0).to_pylist():
            payload = (cell or {}).get("bytes") if isinstance(cell, dict) else None
            if payload:
                yield f"{path.name}#{row}", payload
            row += 1


def _hash_payload(item: Tuple[str, bytes]) -> Tuple[str, Optional[str], Optional[str]]:
    key, payload = item
    return key, hashlib.sha1(payload).hexdigest(), _phash_bytes(payload)


def _rows_for(source: Source, data_root: Path, workers: int) -> Iterator[dict]:
    base = data_root / source.dataset
    files = sorted(p for p in base.glob(source.pattern) if p.is_file())
    if source.kind == "dir":
        files = [p for p in files if p.suffix.lower() in IMAGE_EXT]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for key, sha1, ph in pool.map(_hash_file, [str(p) for p in files], chunksize=64):
                yield {"key": str(Path(key).relative_to(base)), "sha1": sha1, "phash": ph}
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for parquet in files:
                items = _iter_parquet(parquet, source.column)
                for key, sha1, ph in pool.map(_hash_payload, items, chunksize=32):
                    yield {"key": key, "sha1": sha1, "phash": ph}


def check(data_root: str = "data") -> None:
    """Dry run: how many files each source glob matches."""
    root = Path(data_root)
    for source in SOURCES:
        files = [p for p in (root / source.dataset).glob(source.pattern) if p.is_file()]
        if source.kind == "dir":
            files = [p for p in files if p.suffix.lower() in IMAGE_EXT]
        print(f"{source.dataset:12} {source.role:5} {source.kind:7} {len(files):6} files  {source.pattern}")


def build(data_root: str = "data", out_dir: str = "output/dedup/index", workers: int = 8) -> None:
    data_root_p, out = Path(data_root), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for source in SOURCES:
        # hashlib, not hash(): Python's str hash is salted per process, which would
        # rename every part file on each run and defeat resume.
        digest = hashlib.sha1(source.pattern.encode()).hexdigest()[:8]
        tag = f"{source.dataset}.{source.role}.{source.split or 'all'}.{digest}"
        part = out / f"{tag}.jsonl"
        if part.exists():
            print(f"[skip] {tag}")
            continue
        tmp = part.with_suffix(".partial")
        n = bad = 0
        with open(tmp, "w", encoding="utf-8") as handle:
            for row in _rows_for(source, data_root_p, workers):
                row.update(dataset=source.dataset, role=source.role, split=source.split)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
                bad += row["phash"] is None
        tmp.rename(part)
        print(f"[done] {tag}: {n} images, {bad} unreadable")


if __name__ == "__main__":
    fire.Fire({"check": check, "build": build})
