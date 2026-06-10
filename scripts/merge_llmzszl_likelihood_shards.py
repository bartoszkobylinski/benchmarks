#!/usr/bin/env python3
"""Merge sharded LLMzSzL likelihood outputs.

Usage:
  python3 bench/merge_llmzszl_likelihood_shards.py \
    results/llmzszl_likelihood_Qwen__Qwen3.5-27B_n4000_s43_answer_none_shard*of4.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pct(correct: int, n: int) -> float:
    return round(correct / n * 100, 1) if n else 0.0


def merge_counts(shards: list[dict], group: str, min_n: int) -> dict:
    merged = defaultdict(lambda: {"correct": 0, "n": 0})
    for shard in shards:
        for key, val in shard.get("counts", {}).get(group, {}).items():
            merged[key]["correct"] += int(val.get("correct", 0))
            merged[key]["n"] += int(val.get("n", 0))
    return {k: pct(v["correct"], v["n"]) for k, v in merged.items() if v["n"] >= min_n}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("shards", nargs="+")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    shards = [load(path) for path in args.shards]
    if not shards:
        raise SystemExit("no shards")
    keys = ["benchmark", "metric", "dataset", "model", "seed", "source_n", "num_shards"]
    base = {key: shards[0].get(key) for key in keys}
    for shard in shards[1:]:
        cur = {key: shard.get(key) for key in keys}
        if cur != base:
            raise SystemExit(f"shard metadata mismatch:\n{base}\n{cur}")
    expected = int(base.get("num_shards") or 1)
    seen = sorted(int(shard.get("shard_index")) for shard in shards)
    if seen != list(range(expected)):
        raise SystemExit(f"missing shards: expected {list(range(expected))}, got {seen}")

    correct = sum(int(shard["counts"]["overall"]["correct"]) for shard in shards)
    n = sum(int(shard["counts"]["overall"]["n"]) for shard in shards)
    payload = {
        **base,
        "n": n,
        "accuracy": pct(correct, n),
        "merged_from": args.shards,
        "counts": {"overall": {"correct": correct, "n": n}},
        "by_type": merge_counts(shards, "by_type", 15),
        "by_name_top": dict(sorted(merge_counts(shards, "by_name", 20).items(), key=lambda kv: -kv[1])[:40]),
        "by_year": merge_counts(shards, "by_year", 15),
        "secs": round(sum(float(shard.get("secs", 0)) for shard in shards), 1),
        "notes": [
            "Merged from aggregate-only shard outputs; no benchmark item text is stored.",
        ],
    }

    out = args.out
    if not out:
        first = Path(args.shards[0])
        out = str(first.with_name(first.name.split("_shard", 1)[0] + "_merged.json"))
    Path(out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"[saved] {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
