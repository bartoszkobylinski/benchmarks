#!/usr/bin/env python3
"""LLMzSzL MCQ benchmark using answer log-likelihood scoring.

This is closer to lm-eval-harness style MCQ evaluation than bench_mcq.py, which
asks the model to generate a letter. For each item, the model scores each answer
option as a continuation of the same prompt; the highest average log-likelihood
wins.

Usage:
  BASE_MODEL=Qwen/Qwen3.5-9B python3 bench/bench_llmzszl_likelihood.py --n 400 --seed 42
  python3 bench/bench_llmzszl_likelihood.py --model Qwen/Qwen3.5-27B --n 0 --load-in-4bit
  python3 bench/bench_llmzszl_likelihood.py --model Qwen/Qwen3.5-27B --n 4000 --num-shards 4 --shard-index 0
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer


LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def load_items(n: int, seed: int) -> List[dict]:
    path = hf_hub_download("amu-cai/llmzszl-dataset", "llmzszl-test.jsonl", repo_type="dataset")
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    items = []
    for row in rows:
        answers = row.get("answers") or []
        gold = row.get("correct_answer_index")
        if not answers or gold is None or not (0 <= int(gold) < len(answers)):
            continue
        items.append(
            {
                "question": row["question"],
                "answers": answers,
                "gold": int(gold),
                "type": row.get("type", "?"),
                "name": row.get("name", "?"),
                "year": row.get("year"),
            }
        )
    rng = random.Random(seed)
    rng.shuffle(items)
    return items if not n or n >= len(items) else stratified_sample(items, n, seed)


def apply_shard(items: List[dict], num_shards: int, shard_index: int) -> List[dict]:
    if num_shards <= 1:
        return items
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError(f"shard-index must be in [0, {num_shards}), got {shard_index}")
    return [item for idx, item in enumerate(items) if idx % num_shards == shard_index]


def stratified_sample(items: List[dict], n: int, seed: int) -> List[dict]:
    by = defaultdict(list)
    for item in items:
        by[(item["type"], item["name"])].append(item)
    rng = random.Random(seed)
    out = []
    total = len(items)
    for bucket in by.values():
        k = max(1, round(n * len(bucket) / total))
        out.extend(rng.sample(bucket, min(k, len(bucket))))
    rng.shuffle(out)
    return out[:n]


def prompt(item: dict) -> str:
    options = "\n".join(f"{LETTERS[i]}. {answer}" for i, answer in enumerate(item["answers"]))
    return (
        "Pytanie egzaminacyjne wielokrotnego wyboru.\n"
        "Wybierz jedną poprawną odpowiedź.\n\n"
        f"Pytanie: {item['question']}\n"
        f"{options}\n\n"
        "Prawidłowa odpowiedź:"
    )


def continuation(answer: str, mode: str) -> str:
    if mode == "letter":
        return " "
    if mode == "answer":
        return " " + answer
    raise ValueError(f"unknown scoring mode: {mode}")


def score_continuation(model, tok, prompt_text: str, cont_text: str, device, normalize: str) -> float:
    prompt_ids = tok(prompt_text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    cont_ids = tok(cont_text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    if cont_ids.numel() == 0:
        return float("-inf")
    input_ids = torch.cat([prompt_ids, cont_ids], dim=1)
    with torch.no_grad():
        logits = model(input_ids).logits
    # logits at position t predict token t+1.
    start = prompt_ids.shape[1]
    token_logprobs = torch.log_softmax(logits[:, start - 1 : -1, :], dim=-1)
    picked = token_logprobs.gather(2, cont_ids.unsqueeze(-1)).squeeze(-1)
    if normalize == "mean":
        return float(picked.mean().item())
    return float(picked.sum().item())


def score_item(model, tok, item: dict, device, mode: str, normalize: str) -> List[float]:
    p = prompt(item)
    scores = []
    for i, answer in enumerate(item["answers"]):
        if mode == "letter":
            cont = " " + LETTERS[i]
        else:
            cont = continuation(answer, mode)
        scores.append(score_continuation(model, tok, p, cont, device, normalize))
    return scores


def aggregate(rows: List[dict], field: str, min_n: int = 15) -> Dict[str, float]:
    ok = Counter()
    nn = Counter()
    for row in rows:
        key = str(row.get(field, "?"))
        ok[key] += int(row["correct"])
        nn[key] += 1
    return {k: round(ok[k] / nn[k] * 100, 1) for k in nn if nn[k] >= min_n}


def aggregate_counts(rows: List[dict], field: str) -> Dict[str, dict]:
    out = {}
    for row in rows:
        key = str(row.get(field, "?"))
        cur = out.setdefault(key, {"correct": 0, "n": 0})
        cur["correct"] += int(row["correct"])
        cur["n"] += 1
    return out


def wilson_interval(correct: int, n: int, z: float) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    p = correct / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return center - margin, center + margin


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("BASE_MODEL", "Qwen/Qwen3.5-9B"))
    ap.add_argument("--adapter", default=os.environ.get("ADAPTER", ""), help="LoRA adapter (PEFT) na bazie")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--out-dir", default=os.environ.get("BENCH_OUT", "results"))
    ap.add_argument("--mode", choices=["answer", "letter"], default="answer")
    ap.add_argument(
        "--normalize",
        choices=["none", "mean"],
        default="none",
        help="none=sum loglikelihood like lm-eval; mean=length-normalized diagnostic",
    )
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    ap.add_argument("--early-stop-min-n", type=int, default=0)
    ap.add_argument("--early-stop-lower-above", type=float, default=None,
                    help="Stop when Wilson lower CI bound is above this percent threshold.")
    ap.add_argument("--early-stop-upper-below", type=float, default=None,
                    help="Stop when Wilson upper CI bound is below this percent threshold.")
    ap.add_argument("--early-stop-z", type=float, default=1.96,
                    help="Wilson z value; 1.96 is about 95 percent CI.")
    args = ap.parse_args()

    dtype = {
        "auto": "auto",
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[args.dtype]
    quantization_config = None
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    print(f"[load] tokenizer {args.model}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    print(f"[load] model {args.model}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map=("auto" if quantization_config else {"": 0}),  # {"":0} = caly model na GPU (auto offloaduje na CPU)
        quantization_config=quantization_config,
        trust_remote_code=True,
    )
    if args.adapter:
        from peft import PeftModel
        print(f"[load] adapter {args.adapter}", flush=True)
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    device = next(model.parameters()).device

    source_items = load_items(args.n, args.seed)
    items = apply_shard(source_items, args.num_shards, args.shard_index)
    print(
        f"[llmzszl-likelihood] model={args.model} n={len(items)}/{len(source_items)} seed={args.seed} "
        f"mode={args.mode} normalize={args.normalize} shard={args.shard_index}/{args.num_shards}",
        flush=True,
    )
    rows = []
    ok = 0
    early_stop_reason = None
    t0 = time.time()
    for i, item in enumerate(items):
        scores = score_item(model, tok, item, device, args.mode, args.normalize)
        pred = max(range(len(scores)), key=lambda j: scores[j])
        correct = pred == item["gold"]
        ok += int(correct)
        rows.append(
            {
                "type": item["type"],
                "name": item["name"],
                "year": item["year"],
                "gold": item["gold"],
                "pred": pred,
                "correct": correct,
            }
        )
        if (i + 1) % 100 == 0:
            acc_now = ok / (i + 1) * 100
            lo, hi = wilson_interval(ok, i + 1, args.early_stop_z)
            print(
                f"  {i+1}/{len(items)} acc={acc_now:.1f}% "
                f"ci=[{lo*100:.1f},{hi*100:.1f}] ({time.time()-t0:.0f}s)",
                flush=True,
            )
            if args.early_stop_min_n and (i + 1) >= args.early_stop_min_n:
                if args.early_stop_lower_above is not None and lo * 100 > args.early_stop_lower_above:
                    early_stop_reason = (
                        f"lower_ci {lo*100:.2f} > threshold {args.early_stop_lower_above:.2f} "
                        f"after n={i+1}"
                    )
                    print(f"[early-stop] {early_stop_reason}", flush=True)
                    break
                if args.early_stop_upper_below is not None and hi * 100 < args.early_stop_upper_below:
                    early_stop_reason = (
                        f"upper_ci {hi*100:.2f} < threshold {args.early_stop_upper_below:.2f} "
                        f"after n={i+1}"
                    )
                    print(f"[early-stop] {early_stop_reason}", flush=True)
                    break

    evaluated_n = len(rows)
    acc = round(ok / evaluated_n * 100, 1) if evaluated_n else 0.0
    by_type = aggregate(rows, "type")
    by_name = aggregate(rows, "name", min_n=20)
    by_year = aggregate(rows, "year")
    payload = {
        "benchmark": "llmzszl_likelihood",
        "metric": f"accuracy (answer log-likelihood, mode={args.mode}, normalize={args.normalize})",
        "dataset": "amu-cai/llmzszl-dataset:llmzszl-test.jsonl",
        "model": args.model,
        "n": evaluated_n,
        "source_n": len(source_items),
        "seed": args.seed,
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "accuracy": acc,
        "early_stopped": early_stop_reason is not None,
        "early_stop_reason": early_stop_reason,
        "by_type": by_type,
        "by_name_top": dict(sorted(by_name.items(), key=lambda kv: -kv[1])[:40]),
        "by_year": by_year,
        "counts": {
            "overall": {"correct": ok, "n": len(items)},
            "by_type": aggregate_counts(rows, "type"),
            "by_name": aggregate_counts(rows, "name"),
            "by_year": aggregate_counts(rows, "year"),
        },
        "secs": round(time.time() - t0, 1),
        "notes": [
            "Aggregate-only output; no benchmark item text is stored.",
            "Use this beside bench_mcq.py generated-letter scores; the metrics are intentionally different.",
        ],
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_model = args.model.replace("/", "__").replace(":", "_")
    shard_suffix = ""
    if args.num_shards > 1:
        shard_suffix = f"_shard{args.shard_index}of{args.num_shards}"
    out_path = out_dir / (
        f"llmzszl_likelihood_{safe_model}_n{len(source_items)}_s{args.seed}_"
        f"{args.mode}_{args.normalize}{shard_suffix}.json"
    )
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    print(f"[saved] {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
