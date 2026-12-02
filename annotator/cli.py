"""CLI entry point: python -m annotator.cli <command>"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import fire

from .config import DEFAULT_READERS, PipelineConfig, load_dotenv


def read(
    input_path: str,
    output_dir: str = "output/annotate",
    reader: Optional[str] = None,
    limit: Optional[int] = None,
    backend: Optional[str] = None,
    env_file: str = ".env",
) -> None:
    """Layer 2: run the merged reader call for one or all readers."""
    load_dotenv(env_file)
    from .layers import layer2_read

    config = PipelineConfig(work_dir=Path(output_dir))
    readers = [r for r in config.readers if reader is None or r.name == reader]
    if not readers:
        raise SystemExit(f"no reader named '{reader}'; have {[r.name for r in config.readers]}")

    for item in readers:
        if backend:
            item.backend = backend
        out = config.work_dir / f"layer2_{item.name}.jsonl"
        stats = layer2_read.run(input_path, out, item, config=config, limit=limit)
        print(f"[{item.name}] {json.dumps(stats)} -> {out}")


def aggregate(
    base_path: str,
    output_dir: str = "output/annotate",
    aggregator: str = "dawid_skene",
    output_name: str = "layer3_certified.jsonl",
) -> None:
    """Layer 3: aggregate reader votes and certify pathways."""
    from .layers import layer3_aggregate

    config = PipelineConfig(work_dir=Path(output_dir))
    reader_paths = sorted(config.work_dir.glob("layer2_*.jsonl"))
    if not reader_paths:
        raise SystemExit(f"no layer2_*.jsonl under {config.work_dir}")
    out = config.work_dir / output_name
    stats = layer3_aggregate.run(
        base_path, reader_paths, out, config=config, aggregator=aggregator
    )
    print(f"{json.dumps(stats)} -> {out}")
    print(f"readers: {[p.name for p in reader_paths]}")


def trace(
    input_path: str,
    output_dir: str = "output/annotate",
    limit: Optional[int] = None,
    seed: int = 0,
    env_file: str = ".env",
) -> None:
    """Layer 4: write SFT traces for certified rows."""
    load_dotenv(env_file)
    from .layers import layer4_trace

    config = PipelineConfig(work_dir=Path(output_dir))
    out = config.work_dir / "layer4_traces.jsonl"
    result = layer4_trace.run(input_path, out, config=config, limit=limit, seed=seed)
    print(f"{json.dumps(result)} -> {out}")


def bench(
    bench_path: str,
    out_dir: str = "output/eval",
    reader: str = "gpt",
    limit: Optional[int] = None,
    env_file: str = ".env",
) -> None:
    """Evaluate one model on one benchmark, in that benchmark's own taxonomy."""
    load_dotenv(env_file)
    from . import evaluate

    config = PipelineConfig()
    cfg = next((r for r in config.readers if r.name == reader), None)
    if cfg is None:
        raise SystemExit(f"no reader '{reader}'; have {[r.name for r in config.readers]}")
    name = Path(bench_path).parent.name
    out = Path(out_dir) / f"{name}.{reader}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    result = evaluate.run(bench_path, out, cfg, limit=limit)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"-> {out}")


def bench_report(*paths: str) -> None:
    """Summarise one row per result file."""
    from . import evaluate

    evaluate.report(list(paths))


def split(
    input_path: str,
    out_dir: str = "output/splits",
    sft_n: int = 10000,
    rl_n: int = 10000,
    neutral_target: float = 0.25,
    literal_target: float = 0.35,
    seed: int = 0,
) -> None:
    """Layer 5: balance the annotated pool, then split into SFT and RL sets."""
    from .layers import layer5_split

    result = layer5_split.run(input_path, out_dir=out_dir, sft_n=sft_n, rl_n=rl_n,
                              neutral_target=neutral_target, literal_target=literal_target,
                              seed=seed)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def stats(path: str) -> None:
    """Quick distribution summary of a certified file."""
    from collections import Counter

    from .io_utils import read_jsonl

    labels, pathways, sources = Counter(), Counter(), Counter()
    total = 0
    for record in read_jsonl(path):
        total += 1
        labels[record.get("hub_label")] += 1
        pathways[record.get("pathway")] += 1
        sources[record.get("source")] += 1
    print(f"total: {total}")
    print(f"labels:   {dict(labels.most_common())}")
    print(f"pathways: {dict(pathways.most_common())}")
    print(f"sources:  {dict(sources.most_common())}")


if __name__ == "__main__":
    fire.Fire({"read": read, "aggregate": aggregate, "trace": trace,
               "bench": bench, "bench_report": bench_report, "split": split,
               "stats": stats})
