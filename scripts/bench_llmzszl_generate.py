#!/usr/bin/env python3
"""LLMzSzL w trybie GENERACYJNYM (exact letter) — jak dashboard.
Model generuje odpowiedz, parsujemy litere A/B/C/D, exact match. Spojny pipeline dla wszystkich modeli.
Czystosc benchu: tylko agregat. Usage:
  python3 bench_llmzszl_generate.py --model Qwen/Qwen3.5-27B [--adapter /path] --n 400 --seed 42
"""
import argparse
import json
import os
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# te same itemy co bench likelihood (identyczny zbior + sampling) -> apples-to-apples
from bench_llmzszl_likelihood import load_items  # type: ignore

LET = "ABCDEF"


def build_prompt(item):
    opts = item["answers"]
    lines = "\n".join(f"{LET[i]}. {o}" for i, o in enumerate(opts))
    return (f"Pytanie wielokrotnego wyboru. Podaj WYŁĄCZNIE literę poprawnej odpowiedzi (A, B, C, D).\n\n"
            f"Pytanie: {item['question']}\n{lines}\n\nOdpowiedź:"), len(opts)


def gold_idx(item):
    return int(item["gold"])


def parse_letter(text, k):
    m = re.search(r"\b([A-F])\b", text.upper())
    if m and LET.index(m.group(1)) < k:
        return LET.index(m.group(1))
    return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("BASE_MODEL", "Qwen/Qwen3.5-27B"))
    ap.add_argument("--adapter", default=os.environ.get("ADAPTER", ""))
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                 device_map={"": 0}, trust_remote_code=True)
    tag = "base"
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        tag = os.path.basename(args.adapter.rstrip("/"))
    model.eval()

    items = load_items(args.n, args.seed)
    ok = parsed = 0
    t0 = time.time()
    for i, it in enumerate(items):
        prompt, k = build_prompt(it)
        try:
            text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                           tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=8, do_sample=False, pad_token_id=tok.eos_token_id)
        ans = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        pred = parse_letter(ans, k)
        if pred >= 0:
            parsed += 1
        ok += int(pred == gold_idx(it) and pred >= 0)
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(items)} acc={100*ok/(i+1):.1f}% parsed={100*parsed/(i+1):.0f}% ({time.time()-t0:.0f}s)", flush=True)
    n = len(items)
    acc = round(100 * ok / n, 1)
    print(f"FINAL {tag} exact-letter acc={acc}% parsed={100*parsed/n:.0f}% n={n}", flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    safe = (args.model + ("_" + tag if args.adapter else "")).replace("/", "__")
    json.dump({"model": args.model, "adapter": args.adapter, "mode": "generate_letter",
               "n": n, "accuracy": acc, "parsed_pct": round(100*parsed/n, 1)},
              open(os.path.join(args.out_dir, f"llmzszl_gen_{safe}_n{n}.json"), "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
